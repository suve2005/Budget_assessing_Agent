"""Independent verification suite for Stage 2 prompt builder, validator, appender,
progressive pipeline, CLI subprocess execution, and architectural consistency.

Uses dataset/sample_marketing_requests.csv only, mocked/fake LLM providers (ZERO
live Gemini API calls), and tempfile.TemporaryDirectory() for all mutable files.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"
STAGE2_PKG_DIR = CODE_DIR / "stage2_ads"
STAGE2_CLI_SCRIPT = CODE_DIR / "run_stage2_ads.py"
LIVE_WORKSPACE_DB = REPO_ROOT / "workspace" / "current_campaign.sqlite"
LIVE_CONTEXTS_DIR = REPO_ROOT / "workspace" / "contexts"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import initialize_empty_workspace  # noqa: E402
from stage1_context import (  # noqa: E402
    REQUIRED_CONTEXT_SECTIONS,
    AgentInitializer,
    CampaignBriefProcessor,
    EvidenceRetriever,
    GeminiLLMService,
    LLMConfigurationError,
    LLMOutputTruncatedError,
    LLMRequest,
    LLMResponse,
    Stage1ContextPipeline,
)
from stage1_context.llm_service import (  # noqa: E402
    MAX_OUTPUT_TOKENS_ENV_VAR as STAGE1_MAX_OUTPUT_TOKENS_ENV_VAR,
)
from stage2_ads import (  # noqa: E402
    DEFAULT_STAGE2_MAX_OUTPUT_TOKENS,
    REQUIRED_STAGE2_SUBSECTIONS,
    STAGE2_HEADING,
    STAGE2_MAX_OUTPUT_TOKENS_ENV_VAR,
    STAGE2_TOOL_NAMES,
    GeminiStage2ToolLoopService,
    ProgressiveContextPipeline,
    Stage1ContextInvalidError,
    Stage1ContextMissingError,
    Stage2AdsPipeline,
    Stage2ContextAppender,
    Stage2ContextValidator,
    Stage2ContextWriteError,
    Stage2LLMRequest,
    Stage2LLMResponse,
    Stage2PromptBuilder,
    Stage2ToolContext,
    Stage2ToolRegistry,
    Stage2ValidationError,
    ToolCallTraceEntry,
    ToolExecutionResult,
    split_stage1_and_stage2,
    validate_stage1_context_file,
)

_MODULE_TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
_PATCHERS: list[Any] = []
_LIVE_SNAPSHOT_BEFORE: dict[str, str] = {}
_DISALLOWED_DML_RE = re.compile(
    r"\b(?:INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM)\b",
    re.IGNORECASE,
)


def _snapshot_live_files() -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for p in (
        LIVE_WORKSPACE_DB,
        LIVE_CONTEXTS_DIR / "GOAL.md",
        LIVE_CONTEXTS_DIR / "POLICIES.md",
        DATASET_DIR / "sample_marketing_requests.csv",
    ):
        if p.is_file():
            snapshot[p.relative_to(REPO_ROOT).as_posix()] = _sha256_file(p)
    if LIVE_CONTEXTS_DIR.is_dir():
        snapshot["__live_contexts_entries__"] = ",".join(
            sorted(entry.name for entry in LIVE_CONTEXTS_DIR.iterdir())
        )
    return snapshot


def setUpModule() -> None:
    """Isolate unit tests from any developer-local <repo_root>/.env file."""
    global _MODULE_TMP_DIR, _LIVE_SNAPSHOT_BEFORE
    _LIVE_SNAPSHOT_BEFORE = _snapshot_live_files()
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
    if _MODULE_TMP_DIR is not None:
        _MODULE_TMP_DIR.cleanup()
        _MODULE_TMP_DIR = None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _valid_stage1_markdown_case01() -> str:
    """Build valid grounded non-decision Stage 1 Markdown for campaign_03/case_01."""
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
            "plus controlled test `ab-test_01` and video segments `video-segment_01` through "
            "`video-segment_472` provide grounded performance evidence on or before `2026-06-05`."
        ),
        "Promising Advertisements": (
            "Among direct creatives, `ad_13` (video creative on `delivery_01` and `delivery_03`) "
            "and `ad_12` (text-only creative on `delivery_02` and `delivery_04`) show distinct "
            "conversion efficiency in `ab-test_01`. Peer ad `ad_17` remains strictly non-bookable."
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
            "- `case_01`, `campaign_03`, `ad_12`, `ad_13`, `ad_17`, `delivery_01`, `delivery_02`, "
            "`delivery_03`, `delivery_04`, `ab-test_01`, `ad-limit_01`, `video-segment_01`."
        ),
    }
    metadata_block = (
        "## Metadata\n\n"
        "- **Stage:** Stage 1 — Case Context Preparation (Non-Decision Analytical Context)\n"
        "- **Case ID:** `case_01`\n"
        "- **Campaign ID:** `campaign_03`\n"
        "- **As-Of Cutoff:** `2026-06-05`"
    )
    return (
        metadata_block
        + "\n\n"
        + "\n\n".join(f"## {h}\n\n{sections[h]}" for h in REQUIRED_CONTEXT_SECTIONS)
    )


def _valid_stage2_markdown_case01(
    *,
    tag: str = "v1",
    omit_subsection: str | None = None,
    duplicate_subsection: str | None = None,
    swap_subsections: tuple[str, str] | None = None,
    override_bodies: dict[str, str] | None = None,
    extra_text: str = "",
    include_leading_h2: bool = False,
) -> str:
    """Build valid grounded non-decision Stage 2 Markdown (9 H3 subsections) for case_01."""
    bodies: dict[str, str] = {
        "Advertisement Overview": (
            f"[{tag}] Active campaign advertisements for `case_01` include `ad_12` (text-only Starbucks ad "
            "with `Install Now` CTA) and `ad_13` (portrait MP4 video asset `ad_13:asset_0`). Quarantined "
            "peer-brand advertisement `ad_17` (`ad_17:asset_0`) is reviewed strictly as non-bookable context."
        ),
        "Historical Performance Findings": (
            f"[{tag}] Visible deliveries `delivery_01` and `delivery_03` (`ad_13`) alongside `delivery_02` "
            "and `delivery_04` (`ad_12`) are compared in multi-arm experiment `ab-test_01` on or before "
            "`2026-06-05`, subject to active limit `ad-limit_01`."
        ),
        "Creative Analysis": (
            f"[{tag}] `ad_12` relies solely on concise copy and `Install Now` CTA with zero media files, "
            "whereas `ad_13` pairs scheduled-pickup messaging with vertical 360x640 video (`ad_13:asset_0`). "
            "Peer image `ad_17:asset_0` is kept strictly quarantined and non-bookable."
        ),
        "Video Analysis": (
            f"[{tag}] Video metadata for `ad_13:asset_0` confirms 360x640 portrait 30fps 10s H.264/AAC. "
            "Segment metrics (`video-segment_01`, `video-segment_02`, `video-segment_471`, `video-segment_472` "
            "on `delivery_03`) show steepest early drop-off in 0-3000ms (1180 to 690) and peak CTA clicks (36) "
            "during 3000-4000ms. No transcript or separate audio extraction is available offline."
        ),
        "Creative Strengths and Weaknesses": (
            f"[{tag}] `ad_13` demonstrates strong mid-video CTA engagement during `video-segment_02`, "
            "though initial 0-3s hook retention drops by 41.53%. `ad_12` avoids video drop-off complexity "
            "but lacks visual demonstration of scheduled pickup."
        ),
        "Relationship Between Creative and Performance": (
            f"[{tag}] Controlled evidence from `ab-test_01` links the visual demonstration in `ad_13:asset_0` "
            "and its 3-4s CTA peak on `delivery_03` to historical install performance versus text-only `ad_12`."
        ),
        "Promising Advertisements": (
            f"[{tag}] `ad_13` is a promising direct creative candidate for downstream evaluation based on "
            "`ab-test_01` and `video-segment_02`, with `ad_12` offering a complementary text-only baseline. "
            "Do not allocate $100 to `ad_13` in Stage 2; final budgeting belongs to downstream stages."
        ),
        "Risks and Uncertainties": (
            f"[{tag}] Spoken audio transcript for `ad_13:asset_0` is unavailable offline, early hook loss "
            "in `video-segment_01` poses creative fatigue risk, and `ad-limit_01` constrains future delivery."
        ),
        "Evidence References": (
            f"[{tag}] Grounded citations: `case_01`, `campaign_03`, `ad_12`, `ad_13`, `ad_13:asset_0`, "
            "`ad_17`, `ad_17:asset_0`, `delivery_01`, `delivery_02`, `delivery_03`, `delivery_04`, "
            "`ab-test_01`, `ad-limit_01`, `video-segment_01`, `video-segment_02`, `video-segment_471`, "
            "`video-segment_472`."
        ),
    }
    if override_bodies:
        bodies.update(override_bodies)

    order = list(REQUIRED_STAGE2_SUBSECTIONS)
    if omit_subsection is not None:
        order = [h for h in order if h != omit_subsection]
    if swap_subsections is not None:
        a, b = swap_subsections
        ia, ib = order.index(a), order.index(b)
        order[ia], order[ib] = order[ib], order[ia]
    if duplicate_subsection is not None:
        idx = order.index(duplicate_subsection)
        order.insert(idx + 1, duplicate_subsection)

    chunks = [f"### {h}\n\n{bodies[h]}" for h in order]
    if extra_text:
        chunks.append(extra_text)
    body = "\n\n".join(chunks)
    if include_leading_h2:
        return f"## {STAGE2_HEADING}\n\n{body}"
    return body


class _FakeStage1Provider:
    provider_name = "fake-gemini-s1"

    def __init__(self, text: str) -> None:
        self.text = text
        self.model_name = "fake-s1-model"
        self.calls: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        return LLMResponse(
            text=self.text,
            model_name=self.model_name,
            provider_name=self.provider_name,
            input_tokens=300,
            output_tokens=200,
            thoughts_tokens=50,
            total_tokens=550,
            finish_reason="STOP",
        )


class _FakeStage2ToolProvider:
    provider_name = "fake-gemini-s2"

    def __init__(
        self,
        text: str,
        *,
        tool_calls_to_run: list[tuple[str, dict[str, Any]]] | None = None,
        finish_reason: str | None = "STOP",
        raise_exc: Exception | None = None,
    ) -> None:
        self.text = text
        self.model_name = "fake-s2-model"
        self.tool_calls_to_run = tool_calls_to_run or []
        self.finish_reason = finish_reason
        self.raise_exc = raise_exc
        self.requests: list[Stage2LLMRequest] = []

    def run_with_tools(
        self,
        request: Stage2LLMRequest,
        tool_executor: Callable[[str, Any], ToolExecutionResult],
    ) -> Stage2LLMResponse:
        self.requests.append(request)
        if self.raise_exc is not None:
            raise self.raise_exc

        trace: list[ToolCallTraceEntry] = []
        for idx, (tool_name, args) in enumerate(self.tool_calls_to_run):
            res = tool_executor(tool_name, args)
            err_type = res.error.get("error_type") if isinstance(res.error, dict) else None
            trace.append(
                ToolCallTraceEntry(
                    round_index=1,
                    call_index=idx,
                    call_id=f"fake_call_{idx}",
                    tool_name=tool_name,
                    arguments=dict(args),
                    status=res.status,
                    error_type=str(err_type) if err_type else None,
                    attachment_count=len(res.attachments),
                    attachment_mime_types=tuple(a.mime_type for a in res.attachments),
                    assets_inspected=res.assets_inspected,
                )
            )
        return Stage2LLMResponse(
            text=self.text,
            model_name=self.model_name,
            provider_name=self.provider_name,
            rounds_completed=2 if trace else 1,
            tool_call_trace=tuple(trace),
            input_tokens=500,
            output_tokens=300,
            thoughts_tokens=100,
            tool_use_prompt_tokens=60,
            total_tokens=960,
            finish_reason=self.finish_reason,
        )


def _prepare_case01_evidence(tmp_dir: Path) -> tuple[Any, Any, Any, Path, Path]:
    db_path = tmp_dir / "ws.sqlite"
    contexts_dir = tmp_dir / "contexts"
    initialize_empty_workspace(db_path)
    Stage1ContextPipeline(
        dataset_dir=DATASET_DIR,
        workspace_db_path=db_path,
        contexts_dir=contexts_dir,
    ).populate_only(campaign_id="campaign_03")
    init = AgentInitializer(contexts_dir)
    init.initialize()
    foundation = init.validate_and_load()
    evidence = EvidenceRetriever(db_path).retrieve_case_evidence("case_01")
    brief_ctx = CampaignBriefProcessor(db_path).extract_for_evidence(evidence)
    return foundation, evidence, brief_ctx, db_path, contexts_dir


class TestStage2PromptBuilder(unittest.TestCase):
    """Verify 5-part logical order, as_of leakage prevention, and max_output_tokens precedence."""

    def test_five_part_order_and_zero_post_as_of_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            foundation, evidence, brief_ctx, _, _ = _prepare_case01_evidence(Path(tmp))
            stage1_md = _valid_stage1_markdown_case01()
            tool_ctx = Stage2ToolContext(evidence, brief_ctx, stage1_md, DATASET_DIR)
            specs = Stage2ToolRegistry(tool_ctx).tool_specs()

            req = Stage2PromptBuilder().build(
                foundation=foundation,
                stage1_context_markdown=stage1_md,
                evidence=evidence,
                tool_specs=specs,
            )

            p = req.user_prompt
            idx1 = p.index("## Part 1: GOAL")
            idx2 = p.index("## Part 2: POLICIES")
            idx3 = p.index("## Part 3: STAGE 1 ACCUMULATED CONTEXT")
            idx4 = p.index("## Part 4: ACTIVE-CASE ADVERTISEMENT AND CREATIVE INVENTORY")
            idx5 = p.index("## Part 5: STAGE 2 ANALYSIS AND TOOL-USE INSTRUCTIONS")
            self.assertTrue(idx1 < idx2 < idx3 < idx4 < idx5)

            self.assertIn(foundation.goal_markdown.strip()[:40], p)
            self.assertIn(foundation.policies_markdown.strip()[:40], p)
            self.assertIn("`ad_12`", p)
            self.assertIn("`ad_13`", p)
            self.assertIn("`ad_17` [PEER NON-BOOKABLE]", p)
            for name in STAGE2_TOOL_NAMES:
                self.assertIn(f"`{name}`", p)

            # Zero post-as_of leakage
            combined = req.system_instruction + "\n" + req.user_prompt
            self.assertIn("secondary-report_05", evidence.excluded_post_as_of_source_ids)
            for excluded_id in evidence.excluded_post_as_of_source_ids:
                self.assertNotIn(excluded_id, combined)

    def test_max_output_tokens_precedence_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            foundation, evidence, brief_ctx, _, _ = _prepare_case01_evidence(Path(tmp))
            stage1_md = _valid_stage1_markdown_case01()
            specs = Stage2ToolRegistry(
                Stage2ToolContext(evidence, brief_ctx, stage1_md, DATASET_DIR)
            ).tool_specs()

            # Default 8192 when neither env var set
            with patch.dict("os.environ", {}, clear=False) as env:
                env.pop(STAGE2_MAX_OUTPUT_TOKENS_ENV_VAR, None)
                env.pop(STAGE1_MAX_OUTPUT_TOKENS_ENV_VAR, None)
                req = Stage2PromptBuilder().build(foundation, stage1_md, evidence, specs)
                self.assertEqual(req.max_output_tokens, DEFAULT_STAGE2_MAX_OUTPUT_TOKENS)
                self.assertEqual(req.max_output_tokens, 8192)

                # STAGE1_MAX_OUTPUT_TOKENS fallback
                env[STAGE1_MAX_OUTPUT_TOKENS_ENV_VAR] = "12000"
                req_s1 = Stage2PromptBuilder().build(foundation, stage1_md, evidence, specs)
                self.assertEqual(req_s1.max_output_tokens, 12000)

                # STAGE2_MAX_OUTPUT_TOKENS overrides STAGE1_MAX_OUTPUT_TOKENS
                env[STAGE2_MAX_OUTPUT_TOKENS_ENV_VAR] = "16000"
                req_s2 = Stage2PromptBuilder().build(foundation, stage1_md, evidence, specs)
                self.assertEqual(req_s2.max_output_tokens, 16000)

                # Constructor arg overrides env vars
                req_ctor = Stage2PromptBuilder(max_output_tokens=9500).build(
                    foundation, stage1_md, evidence, specs
                )
                self.assertEqual(req_ctor.max_output_tokens, 9500)

                # Invalid env vars rejected
                for bad in ("0", "-10", "not-an-int"):
                    env[STAGE2_MAX_OUTPUT_TOKENS_ENV_VAR] = bad
                    with self.assertRaises(LLMConfigurationError):
                        Stage2PromptBuilder().build(foundation, stage1_md, evidence, specs)

            # Invalid constructor args & empty Stage 1 markdown rejected
            for bad_ctor in (0, -1, True):
                with self.assertRaises(LLMConfigurationError):
                    Stage2PromptBuilder(max_output_tokens=bad_ctor)  # type: ignore[arg-type]
            with self.assertRaises(LLMConfigurationError):
                Stage2PromptBuilder().build(foundation, "   ", evidence, specs)


class TestStage2ContextValidator(unittest.TestCase):
    """Verify structural, grounding, as_of leakage, and all 4 anti-allocation rules."""

    def test_valid_markdown_and_optional_leading_h2_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, evidence, _, _, _ = _prepare_case01_evidence(Path(tmp))
            validator = Stage2ContextValidator()

            res1 = validator.validate(_valid_stage2_markdown_case01(), evidence)
            self.assertTrue(res1.is_valid)
            self.assertEqual(res1.subsections_found, REQUIRED_STAGE2_SUBSECTIONS)
            self.assertIn("ad_13:asset_0", res1.cited_source_ids)
            self.assertIn("video-segment_01", res1.cited_source_ids)

            res2 = validator.validate(
                _valid_stage2_markdown_case01(include_leading_h2=True),
                evidence,
            )
            self.assertTrue(res2.is_valid)

            # Fenced code block containing '## ' must NOT trigger stray-H2 rejection
            fenced = _valid_stage2_markdown_case01(
                extra_text="```markdown\n## Ignored Fenced Heading\n```"
            )
            self.assertTrue(validator.validate(fenced, evidence).is_valid)

    def test_structural_defects_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, evidence, _, _, _ = _prepare_case01_evidence(Path(tmp))
            validator = Stage2ContextValidator()

            # Empty
            with self.assertRaises(Stage2ValidationError):
                validator.validate("   ", evidence)

            # Missing subsection
            with self.assertRaises(Stage2ValidationError):
                validator.validate(
                    _valid_stage2_markdown_case01(omit_subsection="Video Analysis"),
                    evidence,
                )

            # Duplicate subsection
            with self.assertRaises(Stage2ValidationError):
                validator.validate(
                    _valid_stage2_markdown_case01(duplicate_subsection="Creative Analysis"),
                    evidence,
                )

            # Reordered subsections
            with self.assertRaises(Stage2ValidationError):
                validator.validate(
                    _valid_stage2_markdown_case01(
                        swap_subsections=("Creative Analysis", "Video Analysis")
                    ),
                    evidence,
                )

            # Placeholder / too-short subsection
            for bad_body in ("TBD", "TODO", "N/A", "Too short."):
                with self.subTest(bad_body=bad_body):
                    with self.assertRaises(Stage2ValidationError):
                        validator.validate(
                            _valid_stage2_markdown_case01(
                                override_bodies={"Video Analysis": bad_body}
                            ),
                            evidence,
                        )

            # Stray H2 heading inside body
            with self.assertRaises(Stage2ValidationError):
                validator.validate(
                    _valid_stage2_markdown_case01(extra_text="## Unexpected H2 Section\nDetails."),
                    evidence,
                )

    def test_grounding_post_as_of_leak_and_all_four_anti_allocation_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, evidence, _, _, _ = _prepare_case01_evidence(Path(tmp))
            validator = Stage2ContextValidator()

            # Missing grounded citations
            ungrounded_overrides = {
                h: "Substantive analytical paragraph discussing creative framing without citing any IDs."
                for h in REQUIRED_STAGE2_SUBSECTIONS
            }
            with self.assertRaises(Stage2ValidationError):
                validator.validate(
                    _valid_stage2_markdown_case01(override_bodies=ungrounded_overrides),
                    evidence,
                )

            # Only case/campaign IDs (missing ad/asset/delivery/report/segment/comparison ID)
            case_only_overrides = {
                h: "Substantive analytical text referencing case_01 and campaign_03 only without record IDs."
                for h in REQUIRED_STAGE2_SUBSECTIONS
            }
            with self.assertRaises(Stage2ValidationError):
                validator.validate(
                    _valid_stage2_markdown_case01(override_bodies=case_only_overrides),
                    evidence,
                )

            # Post-as_of leaked ID
            with self.assertRaises(Stage2ValidationError) as leak_ctx:
                validator.validate(
                    _valid_stage2_markdown_case01(
                        extra_text="Leaked post-cutoff reference: secondary-report_05."
                    ),
                    evidence,
                )
            self.assertIn("secondary-report_05", str(leak_ctx.exception))

            # All 4 anti-allocation rules
            anti_alloc_violations = (
                ("schema_field_allocations_json", "Output field allocations_json should be populated."),
                ("schema_field_allocation_usd", "Set allocation_usd for ad_13."),
                ("schema_field_unallocated", "Set unallocated_budget_usd to zero."),
                ("heading_final_allocation", "Final Allocation: ad_13 receives budget."),
                ("heading_recommended_allocation", "**Recommended Allocation:** ad_13 primary."),
                ("directive_allocate_dollars", "We should allocate $120.00 to ad_13 immediately."),
                ("directive_commit_dollars", "Commit $80 for delivery_03 scope."),
                ("directive_leave_unallocated", "Leave $50.00 unallocated in reserve."),
            )
            for label, offending_line in anti_alloc_violations:
                with self.subTest(rule=label):
                    with self.assertRaises(Stage2ValidationError) as exc_ctx:
                        validator.validate(
                            _valid_stage2_markdown_case01(extra_text=offending_line),
                            evidence,
                        )
                    self.assertIn("Anti-allocation violation", str(exc_ctx.exception))


class TestStage2ContextAppender(unittest.TestCase):
    """Verify atomic append, SHA-256 preservation, failure safety, and reserved stem blocks."""

    def test_atomic_append_preserves_stage1_sha256_and_handles_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, evidence, _, _, contexts_dir = _prepare_case01_evidence(tmp_path)
            appender = Stage2ContextAppender(contexts_dir)

            # Missing Stage 1 file raises Stage1ContextMissingError
            with self.assertRaises(Stage1ContextMissingError):
                validate_stage1_context_file(appender.target_path("case_01"))

            # Write valid Stage 1 file
            case_file = appender.target_path("case_01")
            stage1_text = "# Case Context: `case_01`\n\n" + _valid_stage1_markdown_case01() + "\n"
            case_file.write_text(stage1_text, encoding="utf-8")
            stage1_sha_orig = _sha256_file(case_file)

            # Validation failure preserves Stage 1 file untouched with zero .tmp leftovers
            bad_resp = Stage2LLMResponse(
                text="Invalid incomplete Stage 2 text",
                model_name="m",
                provider_name="p",
                rounds_completed=1,
                tool_call_trace=(),
            )
            with self.assertRaises(Stage2ValidationError):
                appender.append_stage2(evidence, bad_resp)
            self.assertEqual(_sha256_file(case_file), stage1_sha_orig)
            self.assertEqual(list(contexts_dir.glob("*.tmp")), [])

            # Simulated os.replace failure preserves Stage 1 file untouched and removes .tmp
            good_resp = Stage2LLMResponse(
                text=_valid_stage2_markdown_case01(),
                model_name="gemini-test",
                provider_name="gemini",
                rounds_completed=2,
                tool_call_trace=(
                    ToolCallTraceEntry(
                        round_index=1,
                        call_index=0,
                        call_id="c1",
                        tool_name="get_video_metadata",
                        arguments={"asset_id": "ad_13:asset_0"},
                        status="ok",
                        error_type=None,
                        attachment_count=0,
                        attachment_mime_types=(),
                        assets_inspected=("ad_13:asset_0",),
                    ),
                ),
                input_tokens=400,
                output_tokens=250,
                thoughts_tokens=80,
                tool_use_prompt_tokens=40,
                total_tokens=770,
                finish_reason="STOP",
            )
            with patch("stage2_ads.context_writer.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(Stage2ContextWriteError):
                    appender.append_stage2(evidence, good_resp)
            self.assertEqual(_sha256_file(case_file), stage1_sha_orig)
            self.assertEqual(list(contexts_dir.glob("*.tmp")), [])

            # Real append succeeds and preserves Stage 1 SHA-256 byte-for-byte
            append_res = appender.append_stage2(
                evidence,
                good_resp,
                generated_at="2026-12-13T12:00:00Z",
            )
            self.assertFalse(append_res.already_present)
            self.assertFalse(append_res.replaced_existing_stage2)
            self.assertEqual(append_res.stage1_sha256_before, stage1_sha_orig)
            self.assertEqual(append_res.stage1_sha256_after, stage1_sha_orig)
            self.assertTrue(appender.has_stage2("case_01"))

            full_text = case_file.read_text(encoding="utf-8")
            recovered_s1, recovered_s2 = split_stage1_and_stage2(full_text)
            self.assertEqual(recovered_s1, stage1_text)
            self.assertIsNotNone(recovered_s2)
            self.assertIn("`get_video_metadata=1`", recovered_s2)
            self.assertIn("`ad_13:asset_0`", recovered_s2)

    def test_reserved_stems_unsafe_case_ids_and_corrupted_stage1_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            contexts_dir = Path(tmp) / "contexts"
            contexts_dir.mkdir()
            appender = Stage2ContextAppender(contexts_dir)

            for bad_id in ("GOAL", "POLICIES", "goal", "policies", "../escape", "a/b", ""):
                with self.subTest(bad_id=bad_id):
                    with self.assertRaises(Stage2ContextWriteError):
                        appender.target_path(bad_id)

            # Corrupted Stage 1 files
            corrupt_cases = {
                "case_empty": "   \n",
                "case_missing_h2": "## Case Understanding\nOnly one heading.\n",
                "case_reordered_h2": "\n\n".join(
                    f"## {h}\nbody" for h in reversed(REQUIRED_CONTEXT_SECTIONS)
                ),
            }
            for cid, text in corrupt_cases.items():
                p = contexts_dir / f"{cid}.md"
                p.write_text(text, encoding="utf-8")
                with self.subTest(corrupt=cid):
                    with self.assertRaises(Stage1ContextInvalidError):
                        validate_stage1_context_file(p)


class TestStage2AndProgressivePipelines(unittest.TestCase):
    """Verify Stage 0 -> Stage 1 -> Stage 2 progressive orchestration, resume, and regenerate."""

    def test_fresh_progressive_run_then_duplicate_resume_then_regenerate_stage2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "ws.sqlite"
            contexts_dir = tmp_path / "contexts"
            initialize_empty_workspace(db_path)

            s1_provider = _FakeStage1Provider(_valid_stage1_markdown_case01())
            s2_provider = _FakeStage2ToolProvider(
                _valid_stage2_markdown_case01(tag="run1"),
                tool_calls_to_run=[
                    ("get_ad_creative_assets", {"ad_id": "ad_13"}),
                    ("get_video_metadata", {"asset_id": "ad_13:asset_0"}),
                    ("get_video_segment_metrics", {"ad_id": "ad_13"}),
                ],
            )
            progressive = ProgressiveContextPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=contexts_dir,
                stage1_llm_provider=s1_provider,
                stage2_tool_calling_provider=s2_provider,
            )

            # 1. Fresh Stage 0 -> Stage 1 -> Stage 2 end-to-end run
            run1 = progressive.run(
                campaign_id="campaign_03",
                case_id="case_01",
                stage1_generated_at="2026-12-13T10:00:00Z",
                stage2_generated_at="2026-12-13T10:05:00Z",
            )
            self.assertFalse(run1.stage1_skipped)
            self.assertIsNotNone(run1.stage1_result)
            self.assertFalse(run1.stage2_result.skipped_llm)
            self.assertEqual(len(s1_provider.calls), 1)
            self.assertEqual(len(s2_provider.requests), 1)

            # Confirm accumulated Stage 1 context was passed into Stage 2 prompt
            self.assertIn("`ab-test_01`", s2_provider.requests[0].user_prompt)
            self.assertIn("## Part 3: STAGE 1 ACCUMULATED CONTEXT", s2_provider.requests[0].user_prompt)
            self.assertEqual(run1.stage2_result.assets_inspected, ("ad_13:asset_0",))
            self.assertEqual(
                run1.stage2_result.context_append.stage1_sha256_before,
                run1.stage2_result.context_append.stage1_sha256_after,
            )

            case_path = run1.stage2_result.context_append.output_path
            full_sha_after_run1 = _sha256_file(case_path)
            s1_sha = run1.stage2_result.context_append.stage1_sha256_after

            # 2. Repeated execution (duplicate run / full resume) skips BOTH LLM calls
            run2 = progressive.run(campaign_id="campaign_03", case_id="case_01")
            self.assertTrue(run2.stage1_skipped)
            self.assertIsNone(run2.stage1_result)
            self.assertTrue(run2.stage2_result.skipped_llm)
            self.assertTrue(run2.stage2_result.context_append.already_present)
            self.assertEqual(len(s1_provider.calls), 1)
            self.assertEqual(len(s2_provider.requests), 1)
            self.assertEqual(_sha256_file(case_path), full_sha_after_run1)
            self.assertEqual(
                case_path.read_text(encoding="utf-8").count(f"## {STAGE2_HEADING}"),
                1,
            )

            # 3. Failed regenerate_stage2=True preserves existing Stage 1 + Stage 2 intact
            failing_s2 = _FakeStage2ToolProvider("BROKEN INVALID STAGE 2 OUTPUT")
            failing_prog = ProgressiveContextPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=contexts_dir,
                stage1_llm_provider=s1_provider,
                stage2_tool_calling_provider=failing_s2,
            )
            with self.assertRaises(Stage2ValidationError):
                failing_prog.run(
                    campaign_id="campaign_03",
                    case_id="case_01",
                    regenerate_stage2=True,
                )
            self.assertEqual(_sha256_file(case_path), full_sha_after_run1)

            # 4. Successful regenerate_stage2=True replaces ONLY Stage 2 preserving Stage 1 SHA-256
            regen_s2 = _FakeStage2ToolProvider(_valid_stage2_markdown_case01(tag="run2_regen"))
            regen_prog = ProgressiveContextPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=contexts_dir,
                stage1_llm_provider=s1_provider,
                stage2_tool_calling_provider=regen_s2,
            )
            run3 = regen_prog.run(
                campaign_id="campaign_03",
                case_id="case_01",
                regenerate_stage2=True,
                stage2_generated_at="2026-12-13T11:00:00Z",
            )
            self.assertTrue(run3.stage1_skipped)
            self.assertFalse(run3.stage2_result.skipped_llm)
            self.assertTrue(run3.stage2_result.context_append.replaced_existing_stage2)
            self.assertEqual(run3.stage2_result.context_append.stage1_sha256_before, s1_sha)
            self.assertEqual(run3.stage2_result.context_append.stage1_sha256_after, s1_sha)

            updated_text = case_path.read_text(encoding="utf-8")
            self.assertEqual(updated_text.count(f"## {STAGE2_HEADING}"), 1)
            self.assertIn("[run2_regen]", updated_text)
            self.assertNotIn("[run1]", updated_text)

    def test_partial_resume_skips_stage1_and_runs_only_stage2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "ws.sqlite"
            contexts_dir = tmp_path / "contexts"
            initialize_empty_workspace(db_path)

            # Pre-generate Stage 1 only
            s1_initial = _FakeStage1Provider(_valid_stage1_markdown_case01())
            Stage1ContextPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=contexts_dir,
                llm_provider=s1_initial,
            ).run(campaign_id="campaign_03", case_id="case_01", generated_at="2026-12-13T09:00:00Z")
            stage1_sha = _sha256_file(contexts_dir / "case_01.md")

            # Now run ProgressiveContextPipeline with fresh spies
            s1_spy = _FakeStage1Provider("SHOULD NOT BE CALLED")
            s2_spy = _FakeStage2ToolProvider(_valid_stage2_markdown_case01(tag="partial_resume"))
            res = ProgressiveContextPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=contexts_dir,
                stage1_llm_provider=s1_spy,
                stage2_tool_calling_provider=s2_spy,
            ).run(campaign_id="campaign_03", case_id="case_01")

            self.assertTrue(res.stage1_skipped)
            self.assertEqual(len(s1_spy.calls), 0)
            self.assertEqual(len(s2_spy.requests), 1)
            self.assertFalse(res.stage2_result.skipped_llm)
            self.assertEqual(res.stage2_result.context_append.stage1_sha256_after, stage1_sha)

    def test_stage2_pipeline_defensive_finish_reason_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, _, _, db_path, contexts_dir = _prepare_case01_evidence(tmp_path)
            s1_file = contexts_dir / "case_01.md"
            s1_file.write_text(_valid_stage1_markdown_case01() + "\n", encoding="utf-8")
            sha_before = _sha256_file(s1_file)

            truncated_provider = _FakeStage2ToolProvider(
                _valid_stage2_markdown_case01(),
                finish_reason="FinishReason.MAX_TOKENS",
            )
            pipe = Stage2AdsPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=contexts_dir,
                tool_calling_provider=truncated_provider,
            )
            with self.assertRaises(LLMOutputTruncatedError):
                pipe.run(campaign_id="campaign_03", case_id="case_01")
            self.assertEqual(_sha256_file(s1_file), sha_before)


class TestStage2CLISubprocess(unittest.TestCase):
    """End-to-end offline subprocess verification for code/run_stage2_ads.py."""

    def _clean_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ)
        env.pop("GEMINI_API_KEY", None)
        env.pop("GOOGLE_API_KEY", None)
        env.pop("STAGE1_DOTENV_PATH", None)
        env["STAGE1_LOAD_DOTENV"] = "0"
        if extra:
            env.update(extra)
        return env

    def test_missing_api_key_exits_nonzero_without_corrupting_stage1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, _, _, db_path, contexts_dir = _prepare_case01_evidence(tmp_path)
            s1_file = contexts_dir / "case_01.md"
            s1_file.write_text(_valid_stage1_markdown_case01() + "\n", encoding="utf-8")
            sha_before = _sha256_file(s1_file)

            # analyze-case with missing key
            proc1 = subprocess.run(
                [
                    sys.executable,
                    str(STAGE2_CLI_SCRIPT),
                    "analyze-case",
                    "--dataset-dir",
                    str(DATASET_DIR),
                    "--workspace-db",
                    str(db_path),
                    "--contexts-dir",
                    str(contexts_dir),
                    "--campaign-id",
                    "campaign_03",
                    "--case-id",
                    "case_01",
                ],
                env=self._clean_env(),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc1.returncode, 1)
            self.assertIn("LLMConfigurationError", proc1.stderr)
            self.assertEqual(_sha256_file(s1_file), sha_before)

            # run-progressive on fresh dir with missing key
            fresh_db = tmp_path / "fresh.sqlite"
            fresh_ctx = tmp_path / "fresh_ctx"
            initialize_empty_workspace(fresh_db)
            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(STAGE2_CLI_SCRIPT),
                    "run-progressive",
                    "--dataset-dir",
                    str(DATASET_DIR),
                    "--workspace-db",
                    str(fresh_db),
                    "--contexts-dir",
                    str(fresh_ctx),
                    "--campaign-id",
                    "campaign_03",
                    "--case-id",
                    "case_01",
                ],
                env=self._clean_env(),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 1)
            self.assertIn("LLMConfigurationError", proc2.stderr)

    def test_offline_fake_sdk_cli_run_progressive_and_analyze_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "cli_ws.sqlite"
            contexts_dir = tmp_path / "cli_contexts"
            initialize_empty_workspace(db_path)

            # Inject offline fake google.genai.Client via temp sitecustomize.py on PYTHONPATH
            shim_dir = tmp_path / "fake_sdk_shim"
            shim_dir.mkdir()
            s1_json = json.dumps(_valid_stage1_markdown_case01())
            s2_json = json.dumps(_valid_stage2_markdown_case01(tag="cli_offline"))
            (shim_dir / "sitecustomize.py").write_text(
                f"""
from types import SimpleNamespace
import google.genai as _genai

_S1_TEXT = {s1_json}
_S2_TEXT = {s2_json}

class _FakeModels:
    def __init__(self):
        self._s2_step = 0

    def generate_content(self, *, model, contents, config):
        usage = SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=80,
            thoughts_token_count=20,
            tool_use_prompt_token_count=10,
            total_token_count=230,
        )
        tools = getattr(config, "tools", None)
        if not tools:
            return SimpleNamespace(
                text=_S1_TEXT,
                candidates=[SimpleNamespace(finish_reason="STOP", content=None)],
                usage_metadata=usage,
            )
        if self._s2_step == 0:
            self._s2_step += 1
            fc = SimpleNamespace(name="get_video_metadata", args={{"asset_id": "ad_13:asset_0"}}, id="cli_c1")
            part = SimpleNamespace(thought=False, text=None, function_call=fc)
            cand = SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(role="model", parts=[part]))
            return SimpleNamespace(text=None, function_calls=[fc], candidates=[cand], usage_metadata=usage)
        cand = SimpleNamespace(
            finish_reason="STOP",
            content=SimpleNamespace(role="model", parts=[SimpleNamespace(thought=False, text=_S2_TEXT, function_call=None)]),
        )
        return SimpleNamespace(text=_S2_TEXT, function_calls=[], candidates=[cand], usage_metadata=usage)

class _FakeClient:
    def __init__(self, **kwargs):
        self.models = _FakeModels()

_genai.Client = _FakeClient
""",
                encoding="utf-8",
            )

            existing_pp = os.environ.get("PYTHONPATH", "")
            new_pp = f"{shim_dir}{os.pathsep}{existing_pp}" if existing_pp else str(shim_dir)
            cli_env = self._clean_env(
                {"PYTHONPATH": new_pp, "GEMINI_API_KEY": "offline-fake-key"}
            )

            # 1. run-progressive end-to-end
            proc_prog = subprocess.run(
                [
                    sys.executable,
                    str(STAGE2_CLI_SCRIPT),
                    "run-progressive",
                    "--dataset-dir",
                    str(DATASET_DIR),
                    "--workspace-db",
                    str(db_path),
                    "--contexts-dir",
                    str(contexts_dir),
                    "--campaign-id",
                    "campaign_03",
                    "--case-id",
                    "case_01",
                ],
                env=cli_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_prog.returncode, 0, msg=proc_prog.stderr)
            payload_prog = json.loads(proc_prog.stdout)
            self.assertEqual(payload_prog["campaign_id"], "campaign_03")
            self.assertEqual(payload_prog["case_id"], "case_01")
            self.assertFalse(payload_prog["stage1_skipped"])
            self.assertEqual(payload_prog["stage2"]["tool_calls_count"], 1)
            self.assertEqual(payload_prog["stage2"]["assets_inspected"], ["ad_13:asset_0"])
            self.assertEqual(
                payload_prog["stage2"]["stage1_sha256_before"],
                payload_prog["stage2"]["stage1_sha256_after"],
            )

            # 2. analyze-case idempotent (skips LLM when Stage 2 already present)
            proc_idem = subprocess.run(
                [
                    sys.executable,
                    str(STAGE2_CLI_SCRIPT),
                    "analyze-case",
                    "--dataset-dir",
                    str(DATASET_DIR),
                    "--workspace-db",
                    str(db_path),
                    "--contexts-dir",
                    str(contexts_dir),
                    "--campaign-id",
                    "campaign_03",
                    "--case-id",
                    "case_01",
                ],
                env=cli_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_idem.returncode, 0, msg=proc_idem.stderr)
            payload_idem = json.loads(proc_idem.stdout)
            self.assertTrue(payload_idem["skipped_llm"])
            self.assertTrue(payload_idem["already_present"])

            # 3. analyze-case --regenerate-stage2 replaces Stage 2 preserving Stage 1 SHA-256
            proc_regen = subprocess.run(
                [
                    sys.executable,
                    str(STAGE2_CLI_SCRIPT),
                    "analyze-case",
                    "--dataset-dir",
                    str(DATASET_DIR),
                    "--workspace-db",
                    str(db_path),
                    "--contexts-dir",
                    str(contexts_dir),
                    "--campaign-id",
                    "campaign_03",
                    "--case-id",
                    "case_01",
                    "--regenerate-stage2",
                ],
                env=cli_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_regen.returncode, 0, msg=proc_regen.stderr)
            payload_regen = json.loads(proc_regen.stdout)
            self.assertFalse(payload_regen["skipped_llm"])
            self.assertTrue(payload_regen["replaced_existing_stage2"])
            self.assertEqual(
                payload_regen["stage1_sha256_after"],
                payload_prog["stage2"]["stage1_sha256_after"],
            )


class TestArchitecturalConsistencyAndLiveWorkspaceAudit(unittest.TestCase):
    """Verify AST module boundaries and live workspace/dataset immutability."""

    def test_stage2_ast_no_sqlite3_no_subprocess_no_bare_marketing_requests_no_dml(self) -> None:
        prod_files = sorted(STAGE2_PKG_DIR.glob("*.py")) + [STAGE2_CLI_SCRIPT]
        self.assertGreaterEqual(len(prod_files), 9)

        bare_requests_re = re.compile(r"(?<!sample_)marketing_requests\.csv")
        for py_file in prod_files:
            source = py_file.read_text(encoding="utf-8")
            with self.subTest(file=py_file.relative_to(REPO_ROOT).as_posix()):
                tree = ast.parse(source, filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertNotIn(top, {"sqlite3", "subprocess"})
                    elif isinstance(node, ast.ImportFrom):
                        if node.level == 0 and node.module is not None:
                            top = node.module.split(".")[0]
                            self.assertNotIn(top, {"sqlite3", "subprocess"})
                self.assertIsNone(
                    bare_requests_re.search(source),
                    f"Bare marketing_requests.csv reference found in {py_file.name}",
                )
                self.assertIsNone(
                    _DISALLOWED_DML_RE.search(source),
                    f"Unexpected SQL DML found in {py_file.name}",
                )

    def test_live_workspace_and_dataset_files_remain_intact(self) -> None:
        self.assertTrue(LIVE_WORKSPACE_DB.is_file())
        self.assertTrue((LIVE_CONTEXTS_DIR / "GOAL.md").is_file())
        self.assertTrue((LIVE_CONTEXTS_DIR / "POLICIES.md").is_file())
        self.assertTrue((DATASET_DIR / "sample_marketing_requests.csv").is_file())

        # Verify zero mutation of live workspace DB, live contexts/, or dataset/
        self.assertEqual(_snapshot_live_files(), _LIVE_SNAPSHOT_BEFORE)


if __name__ == "__main__":
    unittest.main()
