"""Focused regression tests for all 5 T-22 Stage 2 remediation areas.

Covers:
  - Area 1: Anti-allocation validation (Stage2ContextValidator)
  - Area 2: Cumulative 16 MiB inline-media limit, SHA-256 deduplication, retry safety & video default
  - Area 3: Secret handling in tool_loop.py (.env allowlist, cause suppression, redaction, precedence)
  - Area 4: Stage 1 / Stage 2 prompt conflict resolution & H3/H4 structure instructions
  - Area 5: Evidence & context integrity (post-as_of matching, Stage 1 metadata/refs, Stage 2 refs,
            pre-replace SHA-256 verification before os.replace)

Strict guarantees:
  - ZERO live Gemini API calls.
  - NEVER reads, opens, prints, modifies, or deletes <repo_root>/.env.
  - Uses dataset/sample_marketing_requests.csv ONLY.
  - Zero skipped tests.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import tempfile
import traceback
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import MagicMock, patch

from google.genai import types as real_genai_types

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import initialize_empty_workspace  # noqa: E402
from stage1_context import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    REQUIRED_CONTEXT_SECTIONS,
    AgentInitializer,
    CampaignBriefProcessor,
    EvidenceRetriever,
    GeminiLLMService,
    LLMAPIError,
    LLMConfigurationError,
    LLMRateLimitError,
    LLMTimeoutError,
    Stage1ContextPipeline,
    Stage1PromptBuilder,
)
from stage2_ads import (  # noqa: E402
    DEFAULT_MAX_SESSION_INLINE_MEDIA_BYTES,
    REQUIRED_STAGE2_SUBSECTIONS,
    GeminiStage2ToolLoopService,
    Stage1ContextInvalidError,
    Stage2ContextAppender,
    Stage2ContextValidator,
    Stage2ContextWriteError,
    Stage2LLMRequest,
    Stage2LLMResponse,
    Stage2PromptBuilder,
    Stage2ToolContext,
    Stage2ToolRegistry,
    Stage2ValidationError,
    ToolExecutionResult,
    ToolMediaAttachment,
    split_stage1_and_stage2,
    validate_stage1_context_file,
)
import stage2_ads.context_writer as stage2_context_writer_module  # noqa: E402

_MODULE_TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
_PATCHERS: list[Any] = []
_CASE_FIXTURE_CACHE: dict[tuple[str, str], tuple[Any, Any, Any]] = {}


def setUpModule() -> None:
    """Isolate all tests in this module from any developer-local <repo_root>/.env file."""
    global _MODULE_TMP_DIR
    _MODULE_TMP_DIR = tempfile.TemporaryDirectory()
    nonexistent_dotenv = Path(_MODULE_TMP_DIR.name) / "nonexistent.env"
    for cls in (GeminiLLMService, GeminiStage2ToolLoopService):
        patcher = patch.object(cls, "_DEFAULT_DOTENV_PATH", nonexistent_dotenv)
        patcher.start()
        _PATCHERS.append(patcher)


def tearDownModule() -> None:
    """Restore patched dotenv paths and clean up temporary directory."""
    global _MODULE_TMP_DIR
    while _PATCHERS:
        _PATCHERS.pop().stop()
    _CASE_FIXTURE_CACHE.clear()
    if _MODULE_TMP_DIR is not None:
        _MODULE_TMP_DIR.cleanup()
        _MODULE_TMP_DIR = None


def _load_sample_case(campaign_id: str, case_id: str) -> tuple[Any, Any, Any]:
    """Load (foundation, evidence, brief_context) from sample_marketing_requests.csv."""
    key = (campaign_id, case_id)
    if key in _CASE_FIXTURE_CACHE:
        return _CASE_FIXTURE_CACHE[key]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "ws.sqlite"
        contexts_dir = tmp_path / "contexts"
        initialize_empty_workspace(db_path)
        Stage1ContextPipeline(
            dataset_dir=DATASET_DIR,
            workspace_db_path=db_path,
            contexts_dir=contexts_dir,
        ).populate_only(campaign_id=campaign_id)
        init = AgentInitializer(contexts_dir)
        init.initialize()
        foundation = init.validate_and_load()
        evidence = EvidenceRetriever(db_path).retrieve_case_evidence(case_id)
        brief_ctx = CampaignBriefProcessor(db_path).extract_for_evidence(evidence)

    result = (foundation, evidence, brief_ctx)
    _CASE_FIXTURE_CACHE[key] = result
    return result


def _build_stage1_file_markdown(
    *,
    include_metadata: bool = True,
    case_id: str = "case_01",
    as_of: str = "2026-06-05",
    evidence_refs_body: str | None = None,
) -> str:
    """Construct a synthetic Stage 1 case context file matching ContextWriter layout."""
    sections = {
        "Case Understanding": (
            "Case `case_01` under `campaign_03` evaluates Starbucks mobile app install evidence "
            "as of `2026-06-05` ahead of the decision deadline while enforcing secondary quality rules."
        ),
        "Campaign Understanding": (
            "The Starbucks campaign brief describes app install acquisition for scheduled pickup "
            "and distinguishes direct brand ads (`ad_12`, `ad_13`) from quarantined peer context (`ad_17`)."
        ),
        "Evidence Findings": (
            "Visible deliveries `delivery_01`, `delivery_02`, `delivery_03`, and `delivery_04` "
            "plus controlled test `ab-test_01` and video segments `video-segment_01` provide "
            "grounded performance evidence on or before `2026-06-05`."
        ),
        "Promising Advertisements": (
            "Direct creatives `ad_13` (`delivery_01`, `delivery_03`) and `ad_12` (`delivery_02`, "
            "`delivery_04`) show distinct conversion efficiency in `ab-test_01`. Peer `ad_17` is non-bookable."
        ),
        "Eligibility and Spending Constraints": (
            "Eligible scopes and active limit `ad-limit_01` govern future booking capacity; "
            "ineligible and peer scopes remain strictly non-bookable directional context."
        ),
        "Secondary Metric Assessment": (
            "Settled secondary reports visible on or before `2026-06-05` are incorporated while "
            "unsettled post-cutoff measurements remain excluded from historical claims."
        ),
        "Risks and Uncertainties": (
            "Sample size limits, pending settlement windows, and creative fatigue risks must be "
            "accounted for by downstream planning stages without overstating observational lifts."
        ),
        "Decision Considerations": (
            "Downstream stages should combine `ab-test_01` lift evidence, active `ad-limit_01` caps, "
            "and Stage 2 creative inspection findings before making any budget decision."
        ),
        "Evidence References": (
            evidence_refs_body
            if evidence_refs_body is not None
            else (
                "- `case_01`, `campaign_03`, `ad_12`, `ad_13`, `ad_17`, `delivery_01`, "
                "`delivery_02`, `delivery_03`, `delivery_04`, `ab-test_01`, `ad-limit_01`."
            )
        ),
    }

    parts: list[str] = [f"# Case Context: {case_id}"]
    if include_metadata:
        parts.append(
            "## Metadata\n\n"
            "- **Stage:** Stage 1 — Case Context Preparation (Non-Decision Analytical Context)\n"
            f"- **Case ID:** `{case_id}`\n"
            "- **Campaign ID:** `campaign_03`\n"
            f"- **As-Of Cutoff:** `{as_of}`"
        )
    parts.extend(f"## {h}\n\n{sections[h]}" for h in REQUIRED_CONTEXT_SECTIONS)
    return "\n\n".join(parts) + "\n"


def _build_stage2_markdown_case01(
    *,
    override_bodies: dict[str, str] | None = None,
    extra_text: str = "",
) -> str:
    """Build valid 9-subsection Stage 2 Markdown for campaign_03/case_01."""
    bodies: dict[str, str] = {
        "Advertisement Overview": (
            "Active campaign advertisements for `case_01` include `ad_12` (text-only Starbucks ad "
            "with `Install Now` CTA) and `ad_13` (portrait MP4 video asset `ad_13:asset_0`). "
            "Quarantined peer-brand advertisement `ad_17` (`ad_17:asset_0`) is non-bookable context."
        ),
        "Historical Performance Findings": (
            "Visible deliveries `delivery_01` and `delivery_03` (`ad_13`) alongside `delivery_02` "
            "and `delivery_04` (`ad_12`) are compared in multi-arm experiment `ab-test_01` on or before "
            "`2026-06-05`, subject to active limit `ad-limit_01`."
        ),
        "Creative Analysis": (
            "`ad_12` relies solely on concise copy and `Install Now` CTA with zero media files, "
            "whereas `ad_13` pairs scheduled-pickup messaging with vertical 360x640 video (`ad_13:asset_0`)."
        ),
        "Video Analysis": (
            "Video metadata for `ad_13:asset_0` confirms 360x640 portrait 30fps 10s H.264/AAC. "
            "Segment metrics (`video-segment_01`, `video-segment_02`) on `delivery_03` show peak CTA clicks "
            "during 3000-4000ms. No transcript or separate audio extraction is available offline."
        ),
        "Creative Strengths and Weaknesses": (
            "`ad_13` demonstrates strong mid-video CTA engagement during `video-segment_02`, "
            "though initial 0-3s hook retention drops. `ad_12` provides a text-only baseline."
        ),
        "Relationship Between Creative and Performance": (
            "Controlled evidence from `ab-test_01` links the visual demonstration in `ad_13:asset_0` "
            "and its 3-4s CTA peak on `delivery_03` to historical install performance versus `ad_12`."
        ),
        "Promising Advertisements": (
            "`ad_13` is a promising direct creative candidate for downstream evaluation based on "
            "`ab-test_01` and `video-segment_02`, with `ad_12` offering a complementary baseline."
        ),
        "Risks and Uncertainties": (
            "Spoken audio transcript for `ad_13:asset_0` is unavailable offline, early hook loss "
            "in `video-segment_01` poses fatigue risk, and `ad-limit_01` constrains future delivery."
        ),
        "Evidence References": (
            "Grounded citations: `case_01`, `campaign_03`, `ad_12`, `ad_13`, `ad_13:asset_0`, "
            "`ad_17`, `ad_17:asset_0`, `delivery_01`, `delivery_02`, `delivery_03`, `delivery_04`, "
            "`ab-test_01`, `ad-limit_01`, `video-segment_01`, `video-segment_02`."
        ),
    }
    if override_bodies:
        bodies.update(override_bodies)
    chunks = [f"### {h}\n\n{bodies[h]}" for h in REQUIRED_STAGE2_SUBSECTIONS]
    if extra_text:
        chunks.append(extra_text)
    return "\n\n".join(chunks)


def _make_usage(
    *,
    prompt: int = 100,
    candidates: int = 40,
    thoughts: int = 10,
    tool_use_prompt: int = 0,
    total: int = 150,
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
        tool_use_prompt_token_count=tool_use_prompt,
        total_token_count=total,
    )


def _make_tool_call_response(
    calls: list[tuple[str, dict[str, Any], str]],
) -> SimpleNamespace:
    fc_objects = [
        SimpleNamespace(name=name, args=args, id=call_id)
        for name, args, call_id in calls
    ]
    parts = [
        SimpleNamespace(thought=False, text=None, function_call=fc)
        for fc in fc_objects
    ]
    candidate = SimpleNamespace(
        finish_reason="STOP",
        content=SimpleNamespace(role="model", parts=parts),
    )
    return SimpleNamespace(
        text=None,
        function_calls=fc_objects,
        candidates=[candidate],
        usage_metadata=_make_usage(),
    )


def _make_text_response(text: str) -> SimpleNamespace:
    candidate = SimpleNamespace(
        finish_reason="STOP",
        content=SimpleNamespace(
            role="model",
            parts=[SimpleNamespace(thought=False, text=text, function_call=None)],
        ),
    )
    return SimpleNamespace(
        text=text,
        function_calls=[],
        candidates=[candidate],
        usage_metadata=_make_usage(),
    )


class _RecordingFakeModels:
    """Fake SDK client.models recording every call and replaying canned outcomes."""

    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: list[Any],
        config: Any,
    ) -> Any:
        self.calls.append(
            {
                "model": model,
                "contents": list(contents),
                "config": config,
            }
        )
        if not self._outcomes:
            raise AssertionError("Unexpected extra generate_content call in test.")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _FakeHTTPError(Exception):
    """Lightweight fake SDK error carrying an HTTP status_code."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class TestArea1AntiAllocationValidation(unittest.TestCase):
    """Area 1: Strengthened anti-allocation rules & zero false positives in Stage2ContextValidator."""

    def test_rejects_prohibited_directives_headings_and_comma_clause_evasions(self) -> None:
        _, evidence, _ = _load_sample_case("campaign_03", "case_01")
        validator = Stage2ContextValidator()

        rejected_cases = (
            ("spend_on", "Spend $50 on ad_01."),
            ("invest_in", "Invest $75 in ad_02."),
            ("deploy_to", "Deploy $100 to ad_03."),
            ("reserve_for", "Reserve $80 for ad_04."),
            ("allocate_usd_suffix", "Allocate 77 USD to ad_04."),
            ("allocate_percent_of_budget", "Allocate 60% of the budget to ad_01."),
            ("target_first_fund_with", "Fund ad_04 with $77."),
            (
                "h3_final_allocation",
                "### Final Allocation\n\nSummary text citing ad_01 and delivery_01.",
            ),
            ("budget_split_label", "Budget split: ad_01 and ad_02."),
            (
                "comma_clause_not_eligible",
                "Since ad_02 is not eligible, allocate $77 to ad_04.",
            ),
            (
                "comma_clause_no_caps",
                "Because there are no caps on scope_1, commit $50 to ad_01.",
            ),
            (
                "comma_clause_instead_of",
                "Instead of ad_02, allocate $77 to ad_04.",
            ),
        )

        for label, snippet in rejected_cases:
            with self.subTest(case=label, snippet=snippet):
                markdown = _build_stage2_markdown_case01(extra_text=snippet)
                with self.assertRaises(Stage2ValidationError) as exc_ctx:
                    validator.validate(markdown, evidence)
                self.assertIn("Anti-allocation violation", str(exc_ctx.exception))

    def test_allows_analytical_framing_and_explicit_negations_without_false_positives(self) -> None:
        _, evidence, _ = _load_sample_case("campaign_03", "case_01")
        validator = Stage2ContextValidator()

        allowed_cases = (
            ("asks_how_to_allocate", "The case request asks how to allocate $171."),
            (
                "allows_booking_up_to",
                "The campaign allows booking up to $80 for ad_01.",
            ),
            (
                "historical_allocation_noun",
                "Historical evidence reports an allocation of $50.",
            ),
            (
                "explicit_same_clause_negation",
                "Stage 2 must not allocate $77 to ad_04 and must not spend $50 on ad_01.",
            ),
        )

        for label, snippet in allowed_cases:
            with self.subTest(case=label, snippet=snippet):
                markdown = _build_stage2_markdown_case01(
                    override_bodies={
                        "Promising Advertisements": (
                            "`ad_13` is a promising direct creative candidate based on `ab-test_01`. "
                            + snippet
                        )
                    }
                )
                result = validator.validate(markdown, evidence)
                self.assertTrue(result.is_valid)


class TestArea2InlineMediaBudgetDedupRetryAndVideoDefault(unittest.TestCase):
    """Area 2: Session 16 MiB inline-media limit, SHA-256 deduplication, retry safety & video default."""

    def test_default_session_media_limit_and_invalid_values_rejected(self) -> None:
        self.assertEqual(DEFAULT_MAX_SESSION_INLINE_MEDIA_BYTES, 16 * 1024 * 1024)

        default_req = Stage2LLMRequest(
            system_instruction="sys",
            user_prompt="usr",
            tool_specs=(),
        )
        self.assertEqual(default_req.max_session_inline_media_bytes, 16 * 1024 * 1024)

        svc = GeminiStage2ToolLoopService(
            client=SimpleNamespace(models=_RecordingFakeModels([])),
            model_name="gemini-test",
            load_dotenv_file=False,
        )
        for bad_limit in (0, -1, -4096, True, False):
            with self.subTest(bad_limit=bad_limit):
                bad_req = Stage2LLMRequest(
                    system_instruction="sys",
                    user_prompt="usr",
                    tool_specs=(),
                    max_session_inline_media_bytes=bad_limit,  # type: ignore[arg-type]
                )
                with self.assertRaises(LLMConfigurationError):
                    svc.run_with_tools(bad_req, lambda _n, _a: None)  # type: ignore[arg-type,return-value]

    def test_video_defaults_to_metadata_only_explicit_true_attaches_and_images_default_inline(
        self,
    ) -> None:
        # Video asset in campaign_03/case_01
        _, ev_03, brief_03 = _load_sample_case("campaign_03", "case_01")
        reg_03 = Stage2ToolRegistry(
            Stage2ToolContext(ev_03, brief_03, "# Stage 1", DATASET_DIR)
        )
        vid_default = reg_03.execute(
            "retrieve_creative_asset",
            {"asset_id": "ad_13:asset_0"},
        )
        self.assertEqual(vid_default.status, "ok")
        self.assertEqual(vid_default.data["delivery_mode"], "metadata_only")
        self.assertFalse(vid_default.data["attached_inline"])
        self.assertFalse(vid_default.data["media_bytes_attached"])
        self.assertEqual(vid_default.attachments, ())
        self.assertIn("note", vid_default.data)
        self.assertIn("include_media_bytes=true", vid_default.data["note"])

        vid_explicit = reg_03.execute(
            "retrieve_creative_asset",
            {"asset_id": "ad_13:asset_0", "include_media_bytes": True},
        )
        self.assertEqual(vid_explicit.status, "ok")
        self.assertEqual(vid_explicit.data["delivery_mode"], "inline_bytes")
        self.assertTrue(vid_explicit.data["attached_inline"])
        self.assertTrue(vid_explicit.data["media_bytes_attached"])
        self.assertEqual(len(vid_explicit.attachments), 1)
        self.assertEqual(vid_explicit.attachments[0].mime_type, "video/mp4")

        # Image asset in campaign_01/case_02 still defaults to inline bytes
        _, ev_01, brief_01 = _load_sample_case("campaign_01", "case_02")
        reg_01 = Stage2ToolRegistry(
            Stage2ToolContext(ev_01, brief_01, "# Stage 1", DATASET_DIR)
        )
        img_default = reg_01.execute(
            "retrieve_creative_asset",
            {"asset_id": "ad_01:asset_0"},
        )
        self.assertEqual(img_default.status, "ok")
        self.assertEqual(img_default.data["delivery_mode"], "inline_bytes")
        self.assertTrue(img_default.data["attached_inline"])
        self.assertTrue(img_default.data["media_bytes_attached"])
        self.assertEqual(len(img_default.attachments), 1)
        self.assertEqual(img_default.attachments[0].mime_type, "image/jpeg")
        self.assertNotIn("note", img_default.data)

    def test_sha256_deduplication_across_rounds_preserves_frozen_tool_result(self) -> None:
        shared_bytes = b"\xff\xd8\xff" + (b"X" * 509)  # 512 bytes
        att1 = ToolMediaAttachment(
            data=shared_bytes,
            mime_type="image/jpeg",
            display_name="ad_01_asset_0.jpg",
        )
        att2 = ToolMediaAttachment(
            data=shared_bytes,
            mime_type="image/jpeg",
            display_name="ad_01_asset_0_again.jpg",
        )
        res1 = ToolExecutionResult(
            tool_name="retrieve_creative_asset",
            status="ok",
            data={
                "asset_id": "ad_01:asset_0",
                "delivery_mode": "inline_bytes",
                "media_bytes_attached": True,
                "attached_inline": True,
            },
            provenance={"case_id": "case_02", "source_ids": ["ad_01"]},
            attachments=(att1,),
            assets_inspected=("ad_01:asset_0",),
        )
        res2 = ToolExecutionResult(
            tool_name="retrieve_creative_asset",
            status="ok",
            data={
                "asset_id": "ad_01:asset_0",
                "delivery_mode": "inline_bytes",
                "media_bytes_attached": True,
                "attached_inline": True,
            },
            provenance={"case_id": "case_02", "source_ids": ["ad_01"]},
            attachments=(att2,),
            assets_inspected=("ad_01:asset_0",),
        )
        queued_results = [res1, res2]

        models = _RecordingFakeModels(
            [
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_01:asset_0"}, "c1")]
                ),
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_01:asset_0"}, "c2")]
                ),
                _make_text_response("Deduplicated session complete."),
            ]
        )
        svc = GeminiStage2ToolLoopService(
            client=SimpleNamespace(models=models),
            model_name="gemini-test",
            load_dotenv_file=False,
        )
        req = Stage2LLMRequest(
            system_instruction="sys",
            user_prompt="usr",
            tool_specs=(),
            max_session_inline_media_bytes=2048,
        )

        resp = svc.run_with_tools(req, lambda _name, _args: queued_results.pop(0))

        self.assertEqual(resp.rounds_completed, 3)
        self.assertEqual(len(resp.tool_call_trace), 2)
        self.assertEqual(resp.tool_call_trace[0].attachment_count, 1)
        self.assertEqual(resp.tool_call_trace[1].attachment_count, 0)
        self.assertEqual(resp.tool_call_trace[1].attachment_mime_types, ())

        # Inspect Round 3 contents: index 4 is Round 2's FunctionResponse Content
        round3_contents = models.calls[2]["contents"]
        fr2 = round3_contents[4].parts[0].function_response
        self.assertEqual(fr2.response["attachment_count"], 0)
        self.assertEqual(fr2.response["attachments"], [])
        self.assertFalse(fr2.parts)
        self.assertEqual(
            fr2.response["deduplicated_attachments"],
            [
                {
                    "display_name": "ad_01_asset_0_again.jpg",
                    "already_provided_as": "ad_01_asset_0.jpg",
                    "byte_size": 512,
                }
            ],
        )
        self.assertEqual(
            fr2.response["session_media_budget"],
            {
                "cumulative_attached_bytes": 512,
                "max_session_inline_media_bytes": 2048,
            },
        )
        self.assertIn("warning", fr2.response)
        self.assertIn("duplicate", fr2.response["warning"].lower())
        self.assertFalse(fr2.response["data"]["attached_inline"])
        self.assertEqual(fr2.response["data"]["delivery_mode"], "metadata_only")

        # Original frozen ToolExecutionResult objects must NOT be mutated
        self.assertEqual(len(res2.attachments), 1)
        self.assertTrue(res2.data["attached_inline"])
        self.assertTrue(res2.data["media_bytes_attached"])
        self.assertEqual(res2.data["delivery_mode"], "inline_bytes")

    def test_cumulative_session_byte_cap_omits_excess_and_preserves_metadata_provenance(
        self,
    ) -> None:
        def _make_asset_res(tag: bytes, size: int, asset_id: str, name: str) -> ToolExecutionResult:
            return ToolExecutionResult(
                tool_name="retrieve_creative_asset",
                status="ok",
                data={
                    "asset_id": asset_id,
                    "file_size_bytes": size,
                    "delivery_mode": "inline_bytes",
                    "media_bytes_attached": True,
                    "attached_inline": True,
                },
                provenance={
                    "case_id": "case_08",
                    "as_of": "2026-06-05",
                    "source_ids": [asset_id.split(":")[0]],
                    "asset_id": asset_id,
                },
                attachments=(
                    ToolMediaAttachment(
                        data=tag * size,
                        mime_type="image/jpeg",
                        display_name=name,
                    ),
                ),
                assets_inspected=(asset_id,),
            )

        results = [
            _make_asset_res(b"A", 400, "ad_33:asset_0", "slide_0.jpg"),
            _make_asset_res(b"B", 500, "ad_33:asset_1", "slide_1.jpg"),
            _make_asset_res(b"C", 200, "ad_33:asset_2", "slide_2.jpg"),
        ]
        models = _RecordingFakeModels(
            [
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_33:asset_0"}, "c1")]
                ),
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_33:asset_1"}, "c2")]
                ),
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_33:asset_2"}, "c3")]
                ),
                _make_text_response("Budget-capped session complete."),
            ]
        )
        svc = GeminiStage2ToolLoopService(
            client=SimpleNamespace(models=models),
            model_name="gemini-test",
            load_dotenv_file=False,
        )
        req = Stage2LLMRequest(
            system_instruction="sys",
            user_prompt="usr",
            tool_specs=(),
            max_session_inline_media_bytes=1000,
        )

        resp = svc.run_with_tools(req, lambda _name, _args: results.pop(0))

        self.assertEqual(resp.rounds_completed, 4)
        self.assertEqual([e.attachment_count for e in resp.tool_call_trace], [1, 1, 0])

        # Round 4 contents index 6 is Round 3's FunctionResponse Content
        fr3 = models.calls[3]["contents"][6].parts[0].function_response
        self.assertFalse(fr3.parts)
        self.assertEqual(fr3.response["attachment_count"], 0)
        self.assertEqual(fr3.response["attachments"], [])
        self.assertEqual(
            fr3.response["omitted_attachments"],
            [
                {
                    "display_name": "slide_2.jpg",
                    "mime_type": "image/jpeg",
                    "byte_size": 200,
                    "reason": "session_inline_media_limit_exceeded",
                }
            ],
        )
        self.assertEqual(
            fr3.response["session_media_budget"],
            {
                "cumulative_attached_bytes": 900,
                "max_session_inline_media_bytes": 1000,
            },
        )
        self.assertIn("warning", fr3.response)
        self.assertEqual(fr3.response["data"]["delivery_mode"], "metadata_only")
        self.assertFalse(fr3.response["data"]["attached_inline"])
        self.assertFalse(fr3.response["data"]["media_bytes_attached"])
        # Metadata & provenance remain intact
        self.assertEqual(fr3.response["data"]["asset_id"], "ad_33:asset_2")
        self.assertEqual(fr3.response["data"]["file_size_bytes"], 200)
        self.assertEqual(fr3.response["provenance"]["asset_id"], "ad_33:asset_2")
        self.assertEqual(fr3.response["provenance"]["source_ids"], ["ad_33"])

    def test_http_429_retry_with_attachments_does_not_double_count_or_duplicate(self) -> None:
        exec_calls: list[str] = []

        def _executor(tool_name: str, args: Any) -> ToolExecutionResult:
            aid = args["asset_id"]
            exec_calls.append(aid)
            if aid == "ad_33:asset_0":
                payload = b"1" * 600
                name = "first.jpg"
            else:
                payload = b"2" * 400
                name = "second.jpg"
            return ToolExecutionResult(
                tool_name=tool_name,
                status="ok",
                data={
                    "asset_id": aid,
                    "delivery_mode": "inline_bytes",
                    "media_bytes_attached": True,
                    "attached_inline": True,
                },
                provenance={"case_id": "case_08", "source_ids": ["ad_33"]},
                attachments=(
                    ToolMediaAttachment(
                        data=payload,
                        mime_type="image/jpeg",
                        display_name=name,
                    ),
                ),
                assets_inspected=(aid,),
            )

        models = _RecordingFakeModels(
            [
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_33:asset_0"}, "c1")]
                ),
                _FakeHTTPError("429 RESOURCE_EXHAUSTED retry me", status_code=429),
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_33:asset_1"}, "c2")]
                ),
                _make_text_response("Recovered cleanly after 429 retry."),
            ]
        )
        sleep_calls: list[float] = []
        svc = GeminiStage2ToolLoopService(
            client=SimpleNamespace(models=models),
            model_name="gemini-test",
            max_retries=2,
            initial_backoff_seconds=0.25,
            sleep_fn=sleep_calls.append,
            load_dotenv_file=False,
        )
        # Cap is exactly 1000 bytes (600 + 400). Double-counting call 1 would push total to 1200+
        # and cause call 2 (400 bytes) to be omitted!
        req = Stage2LLMRequest(
            system_instruction="sys",
            user_prompt="usr",
            tool_specs=(),
            max_session_inline_media_bytes=1000,
        )

        resp = svc.run_with_tools(req, _executor)

        self.assertEqual(sleep_calls, [0.25])
        self.assertEqual(exec_calls, ["ad_33:asset_0", "ad_33:asset_1"])
        self.assertEqual(resp.rounds_completed, 3)
        self.assertEqual([e.attachment_count for e in resp.tool_call_trace], [1, 1])

        # Verify the retried generate_content call (index 2) sent the exact same 3-turn contents
        # as the failed 429 call (index 1) with no duplicated FunctionResponse attachments.
        self.assertEqual(len(models.calls[1]["contents"]), 3)
        self.assertEqual(len(models.calls[2]["contents"]), 3)
        fr1_parts = models.calls[2]["contents"][2].parts[0].function_response.parts
        self.assertEqual(len(fr1_parts), 1)

        # Call 2 also attached cleanly (confirming cumulative bytes stayed at 600 before call 2)
        fr2 = models.calls[3]["contents"][4].parts[0].function_response
        self.assertEqual(fr2.response["attachment_count"], 1)
        self.assertNotIn("omitted_attachments", fr2.response)
        self.assertEqual(len(fr2.parts), 1)


class TestArea3SecretHandlingInToolLoop(unittest.TestCase):
    """Area 3: .env allowlist, exception cause suppression, secret redaction, and key precedence."""

    def test_load_dotenv_vars_allowlists_only_gemini_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dotenv_file = Path(tmp) / "test.env"
            dotenv_file.write_text(
                "GEMINI_API_KEY=dotenv-gemini-key\n"
                "GOOGLE_API_KEY=dotenv-google-key\n"
                "GEMINI_MODEL=gemini-2.5-pro-test\n"
                "AWS_SECRET_ACCESS_KEY=aws-top-secret-value\n"
                "DATABASE_URL=postgres://admin:supersecret@db.local/prod\n"
                "OTHER_SECRET=unrelated-secret-token\n",
                encoding="utf-8",
            )

            loaded = GeminiStage2ToolLoopService._load_dotenv_vars(dotenv_file)
            self.assertEqual(
                loaded,
                {
                    "GEMINI_API_KEY": "dotenv-gemini-key",
                    "GOOGLE_API_KEY": "dotenv-google-key",
                    "GEMINI_MODEL": "gemini-2.5-pro-test",
                },
            )
            self.assertNotIn("AWS_SECRET_ACCESS_KEY", loaded)
            self.assertNotIn("DATABASE_URL", loaded)
            self.assertNotIn("OTHER_SECRET", loaded)

            svc = GeminiStage2ToolLoopService(dotenv_path=dotenv_file)
            self.assertEqual(
                set(svc._dotenv_vars.keys()),
                {"GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL"},
            )
            self.assertNotIn("AWS_SECRET_ACCESS_KEY", svc._dotenv_vars)
            self.assertNotIn("DATABASE_URL", svc._dotenv_vars)
            self.assertNotIn("OTHER_SECRET", svc._dotenv_vars)

    def test_errors_suppress_cause_and_redact_raw_and_aiza_secrets_from_str_and_traceback(
        self,
    ) -> None:
        raw_secret = "custom-raw-secret-token-999111"
        aiza_secret = "AIzaSyTestFakeGoogleKey0123456789ABCDEF"

        req = Stage2LLMRequest(
            system_instruction="sys",
            user_prompt="usr",
            tool_specs=(),
        )

        cases: list[tuple[str, type[Exception], Any, bool]] = [
            (
                "api_error",
                LLMAPIError,
                _FakeHTTPError(
                    f"Backend error for {raw_secret} and {aiza_secret}",
                    status_code=500,
                ),
                False,
            ),
            (
                "rate_limit_error",
                LLMRateLimitError,
                _FakeHTTPError(
                    f"RESOURCE_EXHAUSTED for {raw_secret} and {aiza_secret}",
                    status_code=429,
                ),
                False,
            ),
            (
                "timeout_error",
                LLMTimeoutError,
                TimeoutError(f"Request timed out with {raw_secret} and {aiza_secret}"),
                False,
            ),
            (
                "client_init_error",
                LLMAPIError,
                RuntimeError(f"Client init rejected {raw_secret} and {aiza_secret}"),
                True,
            ),
        ]

        for label, expected_exc_type, raised_exc, fail_on_client_init in cases:
            with self.subTest(case=label):
                if fail_on_client_init:
                    def _failing_client(**_kwargs: Any) -> Any:
                        raise raised_exc

                    fake_genai = SimpleNamespace(Client=_failing_client)
                else:
                    fake_models = _RecordingFakeModels([raised_exc])
                    fake_genai = SimpleNamespace(
                        Client=lambda **_kwargs: SimpleNamespace(models=fake_models)
                    )

                svc = GeminiStage2ToolLoopService(
                    api_key=raw_secret,
                    model_name="gemini-test",
                    max_retries=0,
                    sleep_fn=lambda _s: None,
                    load_dotenv_file=False,
                )
                with patch.object(
                    GeminiStage2ToolLoopService,
                    "_import_genai",
                    return_value=(fake_genai, None, real_genai_types),
                ):
                    with self.assertRaises(expected_exc_type) as exc_ctx:
                        svc.run_with_tools(req, lambda _n, _a: None)  # type: ignore[arg-type,return-value]

                exc = exc_ctx.exception
                self.assertIsNone(exc.__cause__)
                self.assertTrue(exc.__suppress_context__)

                exc_str = str(exc)
                formatted_tb = "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                )
                self.assertNotIn(raw_secret, exc_str)
                self.assertNotIn(aiza_secret, exc_str)
                self.assertNotIn(raw_secret, formatted_tb)
                self.assertNotIn(aiza_secret, formatted_tb)
                self.assertIn("[REDACTED]", exc_str)

    def test_precedence_explicit_over_environ_over_dotenv_over_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dotenv_file = Path(tmp) / "prec.env"
            dotenv_file.write_text(
                "GEMINI_API_KEY=dotenv-key\nGEMINI_MODEL=dotenv-model\n",
                encoding="utf-8",
            )

            with patch.dict("os.environ", {}, clear=False) as env:
                for k in (
                    "GEMINI_API_KEY",
                    "GOOGLE_API_KEY",
                    "GEMINI_MODEL",
                    "STAGE1_DOTENV_PATH",
                    "STAGE1_LOAD_DOTENV",
                ):
                    env.pop(k, None)

                # 1. Default (no dotenv, no env, no explicit)
                svc_default = GeminiStage2ToolLoopService(load_dotenv_file=False)
                self.assertEqual(svc_default.model_name, DEFAULT_GEMINI_MODEL)
                with self.assertRaises(LLMConfigurationError):
                    svc_default._resolve_api_key()

                # 2. .env beats default
                svc_dotenv = GeminiStage2ToolLoopService(dotenv_path=dotenv_file)
                self.assertEqual(svc_dotenv.model_name, "dotenv-model")
                self.assertEqual(svc_dotenv._resolve_api_key(), "dotenv-key")

                # 3. os.environ beats .env
                env["GEMINI_API_KEY"] = "env-key"
                env["GEMINI_MODEL"] = "env-model"
                svc_env = GeminiStage2ToolLoopService(dotenv_path=dotenv_file)
                self.assertEqual(svc_env.model_name, "env-model")
                self.assertEqual(svc_env._resolve_api_key(), "env-key")

                # 4. Explicit constructor args beat os.environ and .env
                svc_explicit = GeminiStage2ToolLoopService(
                    api_key="explicit-key",
                    model_name="explicit-model",
                    dotenv_path=dotenv_file,
                )
                self.assertEqual(svc_explicit.model_name, "explicit-model")
                self.assertEqual(svc_explicit._resolve_api_key(), "explicit-key")


class TestArea4PromptAlignment(unittest.TestCase):
    """Area 4: Stage 1 / Stage 2 prompt alignment & strict 9-H3 / H4 subdivision rules."""

    def test_stage1_prompts_assign_final_allocation_to_downstream_decision_stage(self) -> None:
        foundation, evidence, brief_ctx = _load_sample_case("campaign_03", "case_01")
        req = Stage1PromptBuilder().build(evidence, brief_ctx, foundation=foundation)

        obsolete_phrase = "Stage 2 is strictly responsible for final budget allocation decisions"
        self.assertNotIn(obsolete_phrase, req.system_instruction)
        self.assertNotIn(obsolete_phrase, req.user_prompt)

        for label, text in (
            ("system_instruction", req.system_instruction),
            ("user_prompt", req.user_prompt),
        ):
            with self.subTest(part=label):
                lower = text.lower()
                self.assertIn("downstream decision stage", lower)
                self.assertIn("neither stage 1 nor stage 2", lower)

    def test_stage2_prompts_enforce_only_nine_h3_headings_and_h4_for_subdivisions(self) -> None:
        foundation, evidence, brief_ctx = _load_sample_case("campaign_03", "case_01")
        stage1_md = _build_stage1_file_markdown()
        tool_ctx = Stage2ToolContext(evidence, brief_ctx, stage1_md, DATASET_DIR)
        specs = Stage2ToolRegistry(tool_ctx).tool_specs()

        req = Stage2PromptBuilder().build(
            foundation=foundation,
            stage1_context_markdown=stage1_md,
            evidence=evidence,
            tool_specs=specs,
        )

        for label, text, anchor in (
            ("system_instruction", req.system_instruction, "REQUIRED OUTPUT STRUCTURE:"),
            ("user_prompt", req.user_prompt, "Required 9 Level-3"),
        ):
            with self.subTest(part=label):
                section_block = text[text.index(anchor) :]
                # All 9 required H3 headings listed in exact order inside the structure directive
                positions = [
                    section_block.index(f"`### {h}`") for h in REQUIRED_STAGE2_SUBSECTIONS
                ]
                self.assertEqual(positions, sorted(positions))
                # Explicit instruction to emit ONLY the nine ### headings
                self.assertIn("ONLY", section_block)
                self.assertIn("exact order", section_block.lower())
                # Explicit instruction to use #### or bullet points for subdivisions
                self.assertIn("####", section_block)
                self.assertIn("bullet points", section_block.lower())
                # Explicit prohibition against additional ### headings
                self.assertIn("never create additional", section_block.lower())


class TestArea5EvidenceAndContextIntegrity(unittest.TestCase):
    """Area 5: Post-as_of matching, Stage 1 metadata/refs, Stage 2 refs, and pre-replace SHA-256."""

    def test_post_as_of_matching_case_insensitive_slash_boundaries_and_no_partial_collisions(
        self,
    ) -> None:
        _, base_evidence, _ = _load_sample_case("campaign_03", "case_01")
        evidence = replace(
            base_evidence,
            excluded_post_as_of_source_ids=("del_1", "del_99", "secondary-report_09"),
        )
        validator = Stage2ContextValidator()

        # Must catch case-insensitive variants and '/' boundaries
        leaked_cases = (
            ("upper_del_99", "Leaked uppercase reference DEL_99 in note."),
            ("upper_secondary_report", "Leaked SECONDARY-REPORT_09 in analysis."),
            ("mixed_secondary_report", "Leaked Secondary-Report_09 in analysis."),
            ("slash_del1_del99", "Composite path del_1/del_99 mentioned."),
            ("slash_scope_del99", "Composite path scope_1/del_99 mentioned."),
            ("slash_del1_prefix", "Composite path del_1/summary mentioned."),
        )
        for label, snippet in leaked_cases:
            with self.subTest(leaked=label):
                md = _build_stage2_markdown_case01(extra_text=snippet)
                with self.assertRaises(Stage2ValidationError) as exc_ctx:
                    validator.validate(md, evidence)
                self.assertIn("post-as_of excluded source ID", str(exc_ctx.exception))

        # Must NOT falsely collide on partial-ID superstrings
        safe_md = _build_stage2_markdown_case01(
            extra_text=(
                "Unrelated identifiers del_10, del_12, and my_del_1 are distinct tokens "
                "and must not trigger false post-cutoff matches."
            )
        )
        self.assertTrue(validator.validate(safe_md, evidence).is_valid)

    def test_validate_stage1_context_file_checks_metadata_and_evidence_references(self) -> None:
        _, evidence, _ = _load_sample_case("campaign_03", "case_01")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Valid matching Case ID, As-Of Cutoff, and grounded Evidence References -> PASS
            valid_path = tmp_path / "valid_case_01.md"
            valid_content = _build_stage1_file_markdown(
                include_metadata=True,
                case_id="case_01",
                as_of="2026-06-05",
            )
            valid_path.write_text(valid_content, encoding="utf-8")
            prefix, stage2_block = validate_stage1_context_file(
                valid_path,
                expected_case_id="case_01",
                expected_as_of="2026-06-05",
                valid_source_ids=evidence.valid_source_ids,
            )
            self.assertEqual(prefix, valid_content)
            self.assertIsNone(stage2_block)

            # 2. Mismatched Case ID -> Stage1ContextInvalidError
            bad_case_path = tmp_path / "bad_case_id.md"
            bad_case_path.write_text(
                _build_stage1_file_markdown(case_id="case_99", as_of="2026-06-05"),
                encoding="utf-8",
            )
            with self.assertRaises(Stage1ContextInvalidError) as case_exc:
                validate_stage1_context_file(
                    bad_case_path,
                    expected_case_id="case_01",
                    expected_as_of="2026-06-05",
                    valid_source_ids=evidence.valid_source_ids,
                )
            self.assertIn("Case ID mismatch", str(case_exc.exception))

            # 3. Mismatched As-Of Cutoff -> Stage1ContextInvalidError
            bad_as_of_path = tmp_path / "bad_as_of.md"
            bad_as_of_path.write_text(
                _build_stage1_file_markdown(case_id="case_01", as_of="2026-07-01"),
                encoding="utf-8",
            )
            with self.assertRaises(Stage1ContextInvalidError) as as_of_exc:
                validate_stage1_context_file(
                    bad_as_of_path,
                    expected_case_id="case_01",
                    expected_as_of="2026-06-05",
                    valid_source_ids=evidence.valid_source_ids,
                )
            self.assertIn("As-Of Cutoff mismatch", str(as_of_exc.exception))

            # 4. Missing ## Metadata -> Stage1ContextInvalidError
            missing_meta_path = tmp_path / "missing_meta.md"
            missing_meta_path.write_text(
                _build_stage1_file_markdown(include_metadata=False),
                encoding="utf-8",
            )
            with self.assertRaises(Stage1ContextInvalidError) as meta_exc:
                validate_stage1_context_file(
                    missing_meta_path,
                    expected_case_id="case_01",
                    expected_as_of="2026-06-05",
                    valid_source_ids=evidence.valid_source_ids,
                )
            self.assertIn("Metadata", str(meta_exc.exception))

            # 5. ## Evidence References with zero valid source IDs -> Stage1ContextInvalidError
            ungrounded_refs_path = tmp_path / "ungrounded_refs.md"
            ungrounded_refs_path.write_text(
                _build_stage1_file_markdown(
                    case_id="case_01",
                    as_of="2026-06-05",
                    evidence_refs_body="General qualitative notes with no valid visible IDs.",
                ),
                encoding="utf-8",
            )
            with self.assertRaises(Stage1ContextInvalidError) as refs_exc:
                validate_stage1_context_file(
                    ungrounded_refs_path,
                    expected_case_id="case_01",
                    expected_as_of="2026-06-05",
                    valid_source_ids=evidence.valid_source_ids,
                )
            self.assertIn("Evidence References", str(refs_exc.exception))

    def test_stage2_validator_rejects_evidence_references_without_valid_visible_id(self) -> None:
        _, evidence, _ = _load_sample_case("campaign_03", "case_01")
        validator = Stage2ContextValidator()

        # Other 8 sections cite valid IDs (ad_13, delivery_01, ab-test_01, etc.),
        # but ### Evidence References contains zero valid visible source or asset IDs.
        md = _build_stage2_markdown_case01(
            override_bodies={
                "Evidence References": (
                    "This section summarizes analytical themes qualitatively without citing "
                    "any actual record, advertisement, or asset identifiers."
                )
            }
        )
        with self.assertRaises(Stage2ValidationError) as exc_ctx:
            validator.validate(md, evidence)
        self.assertIn("Evidence References", str(exc_ctx.exception))

    def test_pre_replace_stage1_prefix_sha256_mismatch_raises_before_os_replace(self) -> None:
        _, evidence, _ = _load_sample_case("campaign_03", "case_01")

        with tempfile.TemporaryDirectory() as tmp:
            contexts_dir = Path(tmp) / "contexts"
            contexts_dir.mkdir(parents=True, exist_ok=True)
            case_file = contexts_dir / "case_01.md"

            original_text = _build_stage1_file_markdown(
                include_metadata=True,
                case_id="case_01",
                as_of="2026-06-05",
            )
            case_file.write_text(original_text, encoding="utf-8")
            original_bytes = case_file.read_bytes()
            original_sha256 = hashlib.sha256(original_bytes).hexdigest()

            appender = Stage2ContextAppender(contexts_dir)
            good_resp = Stage2LLMResponse(
                text=_build_stage2_markdown_case01(),
                model_name="gemini-test",
                provider_name="gemini",
                rounds_completed=1,
                tool_call_trace=(),
                finish_reason="STOP",
            )

            real_split = split_stage1_and_stage2

            def _tampering_split(markdown: str) -> tuple[str, str | None]:
                s1, s2 = real_split(markdown)
                # Trigger prefix corruption ONLY on the pre-replace check of combined text
                if s2 is not None:
                    return s1 + "\nCORRUPTED_STAGE1_BYTE\n", s2
                return s1, s2

            replace_spy = MagicMock()
            with (
                patch.object(
                    stage2_context_writer_module,
                    "split_stage1_and_stage2",
                    side_effect=_tampering_split,
                ),
                patch.object(
                    stage2_context_writer_module.os,
                    "replace",
                    replace_spy,
                ),
            ):
                with self.assertRaises(Stage2ContextWriteError) as exc_ctx:
                    appender.append_stage2(
                        evidence,
                        good_resp,
                        generated_at="2026-12-13T12:00:00Z",
                    )

            self.assertIn("Pre-write Stage 1 preservation check failed", str(exc_ctx.exception))
            replace_spy.assert_not_called()
            self.assertEqual(case_file.read_bytes(), original_bytes)
            self.assertEqual(
                hashlib.sha256(case_file.read_bytes()).hexdigest(),
                original_sha256,
            )
            self.assertEqual(list(contexts_dir.glob("*.tmp")), [])
            self.assertEqual([p.name for p in contexts_dir.iterdir()], ["case_01.md"])


if __name__ == "__main__":
    unittest.main()
