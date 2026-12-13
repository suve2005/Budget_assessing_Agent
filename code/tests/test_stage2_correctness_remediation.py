"""Focused regression tests for Stage 2 T-27 correctness remediations.

Covers all four T-27 remediation areas:
  - Area 1: Evidence-backed creative inspection (SHA-256 fingerprinting & dynamic
            identical-asset equivalence, metadata-only vs pixel-attached vs
            pixel-deduplicated vs omitted-cap tracking, Check 1B pixel-grounding
            guard, Check 1C precomputed creative summary disclosure).
  - Area 2: Causal reasoning rules (A/B test validity classifier, Part 4 A/B
            status rendering, validator causal checks on 0-A/B, confounded-only,
            and valid multi-arm controlled cases).
  - Area 3: Factual accuracy (Part 4 deterministic Table A & Table B ground truth,
            Check 3A/3C table row & eligibility integrity, Check 3B report date &
            settlement date verification, end-to-end mocked pipeline rejection
            without mutating Stage 1 on disk).
  - Area 4: Stage 2 decision boundary (prompt guidance, prohibited decision labels,
            prescriptive unallocated directives including after 'and', neutral
            analytical wording, negated meta-instructions, and GOAL quotes).

Strict guarantees:
  - ZERO live Gemini API calls (mocked/fake Gemini clients only).
  - NEVER reads, opens, prints, modifies, or deletes <repo_root>/.env.
  - Uses dataset/sample_marketing_requests.csv ONLY.
  - Zero skipped tests; all temporary files live inside TemporaryDirectory().
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import initialize_empty_workspace  # noqa: E402
from campaign_prep.models import AbTestRecord, AdMediaAsset  # noqa: E402
from stage1_context import (  # noqa: E402
    REQUIRED_CONTEXT_SECTIONS,
    AgentInitializer,
    CampaignBriefProcessor,
    EvidenceRetriever,
    GeminiLLMService,
    Stage1ContextPipeline,
)
from stage1_context.models import AbTestGroup  # noqa: E402
from stage2_ads import (  # noqa: E402
    DEFAULT_MAX_SESSION_INLINE_MEDIA_BYTES,
    REQUIRED_STAGE2_SUBSECTIONS,
    GeminiStage2ToolLoopService,
    Stage2AdsPipeline,
    Stage2ContextAppender,
    Stage2ContextValidator,
    Stage2LLMRequest,
    Stage2LLMResponse,
    Stage2PromptBuilder,
    Stage2ToolContext,
    Stage2ToolError,
    Stage2ToolRegistry,
    Stage2ValidationError,
    ToolCallTraceEntry,
    ToolExecutionResult,
    ToolMediaAttachment,
    build_active_asset_fingerprints,
    compute_file_sha256,
    has_valid_direct_ab_test,
    is_ab_test_group_valid_controlled,
    summarize_asset_inspections,
)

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


def _make_usage(
    *,
    prompt: int = 120,
    candidates: int = 50,
    thoughts: int = 10,
    tool_use_prompt: int = 15,
    total: int = 195,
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
    """Fake SDK client.models recording calls and replaying canned outcomes."""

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


def _build_stage1_context_case02() -> str:
    """Construct a valid Stage 1 case context file for campaign_01/case_02."""
    sections = {
        "Case Understanding": (
            "Case `case_02` under `campaign_01` evaluates IKEA wall-anchoring kit request "
            "evidence as of `2026-01-17` ahead of `2026-01-20` with secondary limit "
            "`kit_request_rejection_rate <= 8%`."
        ),
        "Campaign Understanding": (
            "The IKEA campaign brief describes free wall-anchoring kit requests for eligible "
            "dressers across active ads `ad_01` through `ad_05`."
        ),
        "Evidence Findings": (
            "Twenty visible deliveries (`delivery_05` through `delivery_24`) across scopes "
            "`scope_54`, `scope_40`, `scope_64`, and `scope_35` provide observational evidence "
            "available on or before `2026-01-17`."
        ),
        "Promising Advertisements": (
            "`ad_05` and `ad_04` exhibit lower observed CPOs on eligible scopes (`scope_54`, "
            "`scope_40`), subject to settled secondary rejection rate limits."
        ),
        "Eligibility and Spending Constraints": (
            "Eligible scopes `scope_54` and `scope_40` define bookable inventory; `scope_64` "
            "and `scope_35` are ineligible (`eligible=0`) and strictly non-bookable."
        ),
        "Secondary Metric Assessment": (
            "Settled secondary reports (`secondary-report_06` through `secondary-report_27` "
            "excluding post-cutoff reports) show varying rejection rates; `secondary-report_08` "
            "and `secondary-report_19` remain pending settlement on `2026-01-18`."
        ),
        "Risks and Uncertainties": (
            "Zero direct A/B tests exist as of `2026-01-17`; all creative-to-performance "
            "patterns are observational only and pending secondary reports remain unsettled."
        ),
        "Decision Considerations": (
            "Downstream stages should combine Stage 2 creative findings, eligible scope "
            "capacity ceilings, and pending settlement risk before deciding budget plans."
        ),
        "Evidence References": (
            "- `case_02`, `campaign_01`, `ad_01`, `ad_02`, `ad_03`, `ad_04`, `ad_05`, "
            "`delivery_05`, `delivery_06`, `delivery_07`, `delivery_14`, `delivery_20`, "
            "`outcome-report_40`, `secondary-report_08`."
        ),
    }
    metadata = (
        "## Metadata\n\n"
        "- **Stage:** Stage 1 — Case Context Preparation (Non-Decision Analytical Context)\n"
        "- **Case ID:** `case_02`\n"
        "- **Campaign ID:** `campaign_01`\n"
        "- **As-Of Cutoff:** `2026-01-17`"
    )
    parts = [f"# Case Context: case_02", metadata]
    parts.extend(f"## {h}\n\n{sections[h]}" for h in REQUIRED_CONTEXT_SECTIONS)
    return "\n\n".join(parts) + "\n"


def _build_stage2_markdown_case02(
    *,
    override_bodies: dict[str, str] | None = None,
    extra_text: str = "",
) -> str:
    """Build a valid, neutral, observational, grounded Stage 2 Markdown body for case_02."""
    bodies: dict[str, str] = {
        "Advertisement Overview": (
            "Active campaign advertisements for `case_02` are `ad_01`, `ad_02`, `ad_03`, "
            "`ad_04`, and `ad_05`, each paired with a single JPEG asset (`ad_01:asset_0` through "
            "`ad_05:asset_0`) and CTA `Learn More`. Verified SHA-256 hashes confirm that "
            "`ad_01:asset_0` and `ad_02:asset_0` are byte-identical, and `ad_03:asset_0` and "
            "`ad_04:asset_0` are byte-identical."
        ),
        "Historical Performance Findings": (
            "Twenty visible deliveries on or before `2026-01-17` span eligible scopes `scope_54` "
            "and `scope_40` plus ineligible scopes `scope_64` and `scope_35`. On `delivery_06` "
            "(`ad_05`, `scope_54`, Eligible (1)), spend was $52.00 with 19 confirmed outcomes in "
            "`outcome-report_12` (reported_on `2026-01-09`, CPO $2.74) and 5.00% rejection in "
            "`secondary-report_07`. On `delivery_20` (`ad_03`, `scope_35`, delivery_date `2026-01-05`), "
            "30 confirmed outcomes were reported in `outcome-report_40` on `2026-01-08`. Pending "
            "report `secondary-report_08` settles on `2026-01-18`."
        ),
        "Creative Analysis": (
            "Ad copy differs across `ad_01` through `ad_05` (`ad_01` asks users to check dresser "
            "model eligibility, `ad_02` highlights a free kit, `ad_03` and `ad_04` share identical "
            "child-safety copy and byte-identical media, and `ad_05` uses general anchoring copy). "
            "Visual inspection was not performed for uninspected image assets; no visual depiction "
            "is claimed from filenames or dimensions."
        ),
        "Video Analysis": (
            "No video assets exist for `case_02` (`ad_01` through `ad_05` are static image ads "
            "with zero visible video segment metrics on or before `2026-01-17`)."
        ),
        "Creative Strengths and Weaknesses": (
            "Based strictly on copy and verified catalog metadata, `ad_05` and `ad_04` are "
            "associated with lower rejection rates on several deliveries, while `ad_03` and `ad_04` "
            "share identical copy and media yet exhibit divergent observed rejection outcomes across "
            "scopes, underscoring observational confounding."
        ),
        "Relationship Between Creative and Performance": (
            "Zero randomized controlled A/B tests exist for `case_02` on or before `2026-01-17`. "
            "All creative-to-performance comparisons are observational only and cannot isolate "
            "causal effects; observed differences co-occurred with scope and timing variation."
        ),
        "Promising Advertisements": (
            "**Top Qualifying Candidate:** `ad_05` (`delivery_06` on `scope_54`, CPO $2.74, "
            "rejection rate 5.00%). **Runner-Up Qualifying Candidate:** `ad_04` (`delivery_16` on "
            "`scope_40`, CPO $3.95, rejection rate 5.00%; `secondary-report_08` on `delivery_07` "
            "pending). **Eligible-Scope Capacity Ceiling:** total eligible scope capacity "
            "($154.00) is $17.00 below the $171.00 case budget."
        ),
        "Risks and Uncertainties": (
            "No direct A/B tests exist as of `2026-01-17`, `secondary-report_08` and "
            "`secondary-report_19` remain pending until `2026-01-18`, and no precomputed creative "
            "summaries are available (`precomputed_creative_summary_available=false`)."
        ),
        "Evidence References": (
            "Grounded citations: `case_02`, `campaign_01`, `ad_01`, `ad_02`, `ad_03`, `ad_04`, "
            "`ad_05`, `ad_01:asset_0`, `ad_02:asset_0`, `ad_03:asset_0`, `ad_04:asset_0`, "
            "`ad_05:asset_0`, `delivery_06`, `delivery_07`, `delivery_14`, `delivery_16`, "
            "`delivery_20`, `scope_54`, `scope_40`, `scope_64`, `scope_35`, `outcome-report_12`, "
            "`outcome-report_40`, `secondary-report_07`, `secondary-report_08`, `secondary-report_18`."
        ),
    }
    if override_bodies:
        bodies.update(override_bodies)
    chunks = [f"### {h}\n\n{bodies[h]}" for h in REQUIRED_STAGE2_SUBSECTIONS]
    if extra_text:
        chunks.append(extra_text)
    return "\n\n".join(chunks)


def _build_stage2_markdown_case01(
    *,
    override_bodies: dict[str, str] | None = None,
) -> str:
    """Build a valid Stage 2 Markdown body for campaign_03/case_01 (has valid controlled ab-test_01)."""
    bodies: dict[str, str] = {
        "Advertisement Overview": (
            "Active campaign advertisements for `case_01` include `ad_12` (text-only Starbucks ad) "
            "and `ad_13` (portrait MP4 video `ad_13:asset_0`). Quarantined peer ad `ad_17` "
            "(`ad_17:asset_0`) is strictly non-bookable directional context."
        ),
        "Historical Performance Findings": (
            "Visible deliveries `delivery_01` and `delivery_03` (`ad_13`) alongside `delivery_02` "
            "and `delivery_04` (`ad_12`) are compared in randomized controlled multi-arm test "
            "`ab-test_01` on or before `2026-06-05`, subject to active limit `ad-limit_01`."
        ),
        "Creative Analysis": (
            "`ad_12` is text-only with CTA `Install Now`; `ad_13` pairs identical copy and CTA "
            "with video `ad_13:asset_0`. Peer image `ad_17:asset_0` was not visually inspected "
            "and no visual depiction is claimed."
        ),
        "Video Analysis": (
            "Video metadata for `ad_13:asset_0` confirms 360x640 portrait 30fps 10s H.264/AAC. "
            "Segments `video-segment_01` and `video-segment_02` on `delivery_03` capture early "
            "drop-off and 3-4s CTA clicks. No transcript or separate audio extraction is available."
        ),
        "Creative Strengths and Weaknesses": (
            "`ad_13` demonstrates stronger install-to-order conversion in `ab-test_01` compared "
            "with text-only `ad_12`, though `delivery_01` breached the secondary uninstall limit."
        ),
        "Relationship Between Creative and Performance": (
            "Controlled multi-arm experiment `ab-test_01` isolates the effect of switching from "
            "video (`ad_13`) to text-only (`ad_12`) while holding copy, CTA, audience, placement, "
            "dates, and spend fixed; the video format drove higher fulfilled orders on `delivery_01`."
        ),
        "Promising Advertisements": (
            "**Top Qualifying Candidate:** `ad_13` on eligible scopes subject to `ad-limit_01`, "
            "with `ad_12` as a lower-uninstall baseline."
        ),
        "Risks and Uncertainties": (
            "Transcript and separate audio extraction are unavailable offline, `secondary-report_04` "
            "on `delivery_04` remains pending settlement on `2026-06-08`, and `ad-limit_01` caps spend."
        ),
        "Evidence References": (
            "Grounded citations: `case_01`, `campaign_03`, `ad_12`, `ad_13`, `ad_13:asset_0`, "
            "`ad_17`, `ad_17:asset_0`, `delivery_01`, `delivery_02`, `delivery_03`, `delivery_04`, "
            "`ab-test_01`, `ad-limit_01`, `video-segment_01`, `video-segment_02`, `secondary-report_04`."
        ),
    }
    if override_bodies:
        bodies.update(override_bodies)
    return "\n\n".join(f"### {h}\n\n{bodies[h]}" for h in REQUIRED_STAGE2_SUBSECTIONS)


def _make_trace_entry(
    *,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    status: str = "ok",
    attachment_count: int = 0,
    attachment_mime_types: tuple[str, ...] = (),
    assets_inspected: tuple[str, ...] = (),
    assets_metadata_inspected: tuple[str, ...] = (),
    assets_visually_inspected: tuple[str, ...] = (),
    visual_inspection_mode: str = "none",
    deduplicated_attachment_count: int = 0,
    omitted_attachment_count: int = 0,
    round_index: int = 1,
    call_index: int = 0,
) -> ToolCallTraceEntry:
    return ToolCallTraceEntry(
        round_index=round_index,
        call_index=call_index,
        call_id=f"call_{round_index}_{call_index}",
        tool_name=tool_name,
        arguments=arguments or {},
        status=status,  # type: ignore[arg-type]
        error_type=None if status == "ok" else "tool_error",
        attachment_count=attachment_count,
        attachment_mime_types=attachment_mime_types,
        assets_inspected=assets_inspected,
        assets_metadata_inspected=assets_metadata_inspected,
        assets_visually_inspected=assets_visually_inspected,
        visual_inspection_mode=visual_inspection_mode,  # type: ignore[arg-type]
        deduplicated_attachment_count=deduplicated_attachment_count,
        omitted_attachment_count=omitted_attachment_count,
    )


def _make_synthetic_ab_group(
    *,
    comparison_id: str = "ab-test_synth",
    reported_on: str = "2026-01-10",
    assignment_method: str | None = "Randomized 50/50 user split",
    changed_element: str | None = "CTA label changed from Learn More to Get Kit",
    held_fixed: str | None = "Copy, image, audience, placement, spend, and dates",
    distinct_arm_count: int = 2,
    is_multi_arm_complete: bool = True,
    arm_overrides: tuple[tuple[str, str, str | None, str | None, str | None], ...] | None = None,
) -> AbTestGroup:
    if arm_overrides is None:
        arms = tuple(
            AbTestRecord(
                comparison_id=comparison_id,
                arm_id=f"arm_{idx + 1}",
                delivery_id=f"delivery_{idx + 5}",
                assignment_method=assignment_method,
                changed_element=changed_element,
                held_fixed=held_fixed,
                reported_on=reported_on,
            )
            for idx in range(max(1, distinct_arm_count))
        )
    else:
        arms = tuple(
            AbTestRecord(
                comparison_id=comparison_id,
                arm_id=arm_id,
                delivery_id=deliv_id,
                assignment_method=a_method,
                changed_element=a_changed,
                held_fixed=a_fixed,
                reported_on=reported_on,
            )
            for arm_id, deliv_id, a_method, a_changed, a_fixed in arm_overrides
        )
    return AbTestGroup(
        comparison_id=comparison_id,
        reported_on=reported_on,
        assignment_method=assignment_method,
        changed_element=changed_element,
        held_fixed=held_fixed,
        arms=arms,
        distinct_arm_count=distinct_arm_count,
        is_multi_arm_complete=is_multi_arm_complete,
    )


# =============================================================================
# AREA 1: Evidence-Backed Creative Inspection
# =============================================================================


class TestArea1Sha256FingerprintingAndEquivalence(unittest.TestCase):
    """Area 1.1: Dynamic SHA-256 fingerprinting, identical-asset detection, tools & prompt."""

    def test_compute_file_sha256_and_dynamic_synthetic_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a = root / "media" / "alpha"
            dir_b = root / "media" / "beta"
            dir_a.mkdir(parents=True)
            dir_b.mkdir(parents=True)

            shared_payload = b"\xff\xd8\xff\xe0SYNTHETIC_SHARED_IMAGE_BYTES_12345"
            unique_payload = b"\xff\xd8\xff\xe0SYNTHETIC_UNIQUE_IMAGE_BYTES_99999"

            file_1 = dir_a / "family-scene-preview.jpg"
            file_2 = dir_b / "dresser-closeup-final.jpg"
            file_3 = dir_b / "completely-different.jpg"
            file_1.write_bytes(shared_payload)
            file_2.write_bytes(shared_payload)
            file_3.write_bytes(unique_payload)

            expected_shared_sha = hashlib.sha256(shared_payload).hexdigest()
            expected_unique_sha = hashlib.sha256(unique_payload).hexdigest()

            self.assertEqual(compute_file_sha256(file_1), expected_shared_sha)
            self.assertEqual(compute_file_sha256(file_2), expected_shared_sha)
            self.assertEqual(compute_file_sha256(file_3), expected_unique_sha)

            with self.assertRaises(Stage2ToolError) as missing_cm:
                compute_file_sha256(root / "does_not_exist.jpg")
            self.assertEqual(missing_cm.exception.error_type, "file_not_found")

            assets = [
                AdMediaAsset("ad_10", 0, "media/alpha/family-scene-preview.jpg", "image", ".jpg"),
                AdMediaAsset("ad_11", 0, "media/beta/dresser-closeup-final.jpg", "image", ".jpg"),
                AdMediaAsset("ad_12", 0, "media/beta/completely-different.jpg", "image", ".jpg"),
            ]
            fps, groups = build_active_asset_fingerprints(assets, root)

            self.assertEqual(fps["ad_10:asset_0"].sha256, expected_shared_sha)
            self.assertEqual(fps["ad_11:asset_0"].sha256, expected_shared_sha)
            self.assertEqual(fps["ad_12:asset_0"].sha256, expected_unique_sha)

            self.assertTrue(fps["ad_10:asset_0"].exists_on_disk)
            self.assertEqual(fps["ad_10:asset_0"].file_size_bytes, len(shared_payload))
            self.assertEqual(fps["ad_10:asset_0"].identical_to_asset_ids, ("ad_11:asset_0",))
            self.assertEqual(fps["ad_11:asset_0"].identical_to_asset_ids, ("ad_10:asset_0",))
            self.assertEqual(fps["ad_12:asset_0"].identical_to_asset_ids, ())

            self.assertEqual(groups, ((expected_shared_sha, ("ad_10:asset_0", "ad_11:asset_0")),))

    def test_real_campaign_01_dynamic_sha256_equivalence_across_distinct_filenames(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        fps, groups = build_active_asset_fingerprints(ev_02.ad_media_assets, DATASET_DIR)

        fp_03 = fps["ad_03:asset_0"]
        fp_04 = fps["ad_04:asset_0"]
        fp_05 = fps["ad_05:asset_0"]

        self.assertNotEqual(fp_03.media_path, fp_04.media_path)
        self.assertTrue(fp_03.exists_on_disk)
        self.assertTrue(fp_04.exists_on_disk)
        self.assertIsNotNone(fp_03.sha256)
        self.assertEqual(fp_03.sha256, fp_04.sha256)
        self.assertEqual(
            fp_03.sha256,
            hashlib.sha256((DATASET_DIR / fp_03.media_path).read_bytes()).hexdigest(),
        )
        self.assertEqual(fp_03.identical_to_asset_ids, ("ad_04:asset_0",))
        self.assertEqual(fp_04.identical_to_asset_ids, ("ad_03:asset_0",))
        self.assertEqual(fp_05.identical_to_asset_ids, ())
        self.assertNotEqual(fp_05.sha256, fp_03.sha256)

        group_tuples = [grp for _, grp in groups]
        self.assertIn(("ad_03:asset_0", "ad_04:asset_0"), group_tuples)
        self.assertIn(("ad_01:asset_0", "ad_02:asset_0"), group_tuples)

    def test_missing_and_path_escaping_assets_gracefully_yield_null_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            outside = Path(tmp) / "secret.jpg"
            outside.write_bytes(b"OUTSIDE_BYTES")

            symlink_escape = root / "escape.jpg"
            symlink_escape.symlink_to(outside)

            assets = [
                AdMediaAsset("ad_01", 0, "media/missing.jpg", "image", ".jpg"),
                AdMediaAsset("ad_02", 0, "../secret.jpg", "image", ".jpg"),
                AdMediaAsset("ad_03", 0, "/etc/passwd", "image", ".jpg"),
                AdMediaAsset("ad_04", 0, "escape.jpg", "image", ".jpg"),
            ]
            fps, groups = build_active_asset_fingerprints(assets, root)

            self.assertEqual(groups, ())
            for aid in ("ad_01:asset_0", "ad_02:asset_0", "ad_03:asset_0", "ad_04:asset_0"):
                with self.subTest(asset_id=aid):
                    fp = fps[aid]
                    self.assertFalse(fp.exists_on_disk)
                    self.assertIsNone(fp.file_size_bytes)
                    self.assertIsNone(fp.sha256)
                    self.assertEqual(fp.identical_to_asset_ids, ())

    def test_all_four_creative_tools_return_verified_sha256_and_identical_siblings(self) -> None:
        _, ev_02, brief_02 = _load_sample_case("campaign_01", "case_02")
        registry = Stage2ToolRegistry(
            Stage2ToolContext(ev_02, brief_02, _build_stage1_context_case02(), DATASET_DIR)
        )
        expected_sha = compute_file_sha256(
            DATASET_DIR / registry.context.assets_by_id["ad_03:asset_0"].media_path
        )

        # 1. get_ad_creative_assets
        r_assets = registry.execute("get_ad_creative_assets", {"ad_id": "ad_03"})
        self.assertEqual(r_assets.status, "ok")
        self.assertEqual(r_assets.data["assets"][0]["sha256"], expected_sha)
        self.assertEqual(
            r_assets.data["assets"][0]["identical_to_asset_ids"], ["ad_04:asset_0"]
        )

        # 2. retrieve_creative_asset
        r_ret = registry.execute("retrieve_creative_asset", {"asset_id": "ad_03:asset_0"})
        self.assertEqual(r_ret.status, "ok")
        self.assertEqual(r_ret.data["sha256"], expected_sha)
        self.assertEqual(r_ret.data["identical_to_asset_ids"], ["ad_04:asset_0"])

        # 3. get_image_details (default metadata-only)
        r_det = registry.execute("get_image_details", {"asset_id": "ad_04:asset_0"})
        self.assertEqual(r_det.status, "ok")
        self.assertEqual(r_det.data["sha256"], expected_sha)
        self.assertEqual(r_det.data["identical_to_asset_ids"], ["ad_03:asset_0"])
        self.assertFalse(r_det.data["image_bytes_attached"])
        self.assertEqual(r_det.attachments, ())

        # 4. get_ad_creative_summary
        r_sum = registry.execute("get_ad_creative_summary", {"ad_id": "ad_03"})
        self.assertEqual(r_sum.status, "ok")
        self.assertFalse(r_sum.data["precomputed_creative_summary_available"])
        media_assets = r_sum.data["catalog_metadata"]["media_assets"]
        self.assertEqual(media_assets[0]["sha256"], expected_sha)
        self.assertEqual(media_assets[0]["identical_to_asset_ids"], ["ad_04:asset_0"])

    def test_prompt_builder_emits_sha256_identical_groups_and_prohibits_filename_inference(
        self,
    ) -> None:
        foundation, ev_02, brief_02 = _load_sample_case("campaign_01", "case_02")
        registry = Stage2ToolRegistry(
            Stage2ToolContext(ev_02, brief_02, _build_stage1_context_case02(), DATASET_DIR)
        )
        req = Stage2PromptBuilder().build(
            foundation,
            _build_stage1_context_case02(),
            ev_02,
            registry.tool_specs(),
            dataset_dir=DATASET_DIR,
        )

        fp_03 = registry.context.asset_fingerprints["ad_03:asset_0"]
        assert fp_03.sha256 is not None

        self.assertIn(f"sha256=`{fp_03.sha256[:16]}`", req.user_prompt)
        self.assertIn(
            "### Byte-Identical Creative Asset Groups (Verified SHA-256)",
            req.user_prompt,
        )
        self.assertIn("BYTE-IDENTICAL MEDIA FILES — ZERO VISUAL DIFFERENCE", req.user_prompt)
        self.assertIn("`ad_03:asset_0`, `ad_04:asset_0`", req.user_prompt)

        # Filename/path/dimension inference prohibition in both system instruction and user prompt
        self.assertIn(
            "Filenames, file paths, and pixel dimensions are catalog identifiers ONLY",
            req.system_instruction,
        )
        self.assertIn(
            "Filenames, file paths, and pixel dimensions are catalog identifiers ONLY",
            req.user_prompt,
        )

    def test_tool_descriptions_clarify_get_image_details_default_is_metadata_only(self) -> None:
        _, ev_02, brief_02 = _load_sample_case("campaign_01", "case_02")
        registry = Stage2ToolRegistry(
            Stage2ToolContext(ev_02, brief_02, _build_stage1_context_case02(), DATASET_DIR)
        )
        specs = {spec.name: spec for spec in registry.tool_specs()}
        img_spec = specs["get_image_details"]

        self.assertIn("include_image_bytes=false", img_spec.description)
        self.assertIn("metadata ONLY", img_spec.description)
        self.assertIn("zero pixels attached", img_spec.description)
        param_desc = img_spec.parameters_json_schema["properties"]["include_image_bytes"][
            "description"
        ]
        self.assertIn("metadata ONLY", param_desc)
        self.assertIn("zero pixels attached", param_desc)


class TestArea1VisualInspectionTrackingAndHeader(unittest.TestCase):
    """Area 1.2: Metadata-only vs pixel-attached vs pixel-deduplicated vs omitted-cap tracking."""

    def test_metadata_only_get_image_details_tracks_zero_visual_inspection(self) -> None:
        _, ev_02, brief_02 = _load_sample_case("campaign_01", "case_02")
        registry = Stage2ToolRegistry(
            Stage2ToolContext(ev_02, brief_02, _build_stage1_context_case02(), DATASET_DIR)
        )
        fake_models = _RecordingFakeModels(
            [
                _make_tool_call_response(
                    [("get_image_details", {"asset_id": "ad_01:asset_0"}, "c1")]
                ),
                _make_text_response(_build_stage2_markdown_case02()),
            ]
        )
        svc = GeminiStage2ToolLoopService(
            client=SimpleNamespace(models=fake_models),
            model_name="gemini-test",
            load_dotenv_file=False,
        )
        req = Stage2LLMRequest(
            system_instruction="sys",
            user_prompt="usr",
            tool_specs=registry.tool_specs(),
        )
        resp = svc.run_with_tools(req, registry.execute)

        self.assertEqual(len(resp.tool_call_trace), 1)
        entry = resp.tool_call_trace[0]
        self.assertEqual(entry.visual_inspection_mode, "metadata_only")
        self.assertEqual(entry.assets_metadata_inspected, ("ad_01:asset_0",))
        self.assertEqual(entry.assets_visually_inspected, ())
        self.assertEqual(entry.attachment_count, 0)

        meta, visual = summarize_asset_inspections(resp.tool_call_trace)
        self.assertEqual(meta, ("ad_01:asset_0",))
        self.assertEqual(visual, ())

    def test_pixel_attached_retrieve_and_get_image_details_track_visual_inspection(self) -> None:
        _, ev_02, brief_02 = _load_sample_case("campaign_01", "case_02")
        registry = Stage2ToolRegistry(
            Stage2ToolContext(ev_02, brief_02, _build_stage1_context_case02(), DATASET_DIR)
        )
        fake_models = _RecordingFakeModels(
            [
                _make_tool_call_response(
                    [
                        ("retrieve_creative_asset", {"asset_id": "ad_01:asset_0"}, "c1"),
                        (
                            "get_image_details",
                            {"asset_id": "ad_05:asset_0", "include_image_bytes": True},
                            "c2",
                        ),
                    ]
                ),
                _make_text_response(_build_stage2_markdown_case02()),
            ]
        )
        svc = GeminiStage2ToolLoopService(
            client=SimpleNamespace(models=fake_models),
            model_name="gemini-test",
            load_dotenv_file=False,
        )
        req = Stage2LLMRequest(
            system_instruction="sys",
            user_prompt="usr",
            tool_specs=registry.tool_specs(),
        )
        resp = svc.run_with_tools(req, registry.execute)

        self.assertEqual(len(resp.tool_call_trace), 2)
        e1, e2 = resp.tool_call_trace
        self.assertEqual(e1.visual_inspection_mode, "pixels_attached")
        self.assertEqual(e1.assets_visually_inspected, ("ad_01:asset_0",))
        self.assertEqual(e1.attachment_count, 1)

        self.assertEqual(e2.visual_inspection_mode, "pixels_attached")
        self.assertEqual(e2.assets_visually_inspected, ("ad_05:asset_0",))
        self.assertEqual(e2.attachment_count, 1)

        meta, visual = summarize_asset_inspections(resp.tool_call_trace)
        self.assertEqual(meta, ("ad_01:asset_0", "ad_05:asset_0"))
        self.assertEqual(visual, ("ad_01:asset_0", "ad_05:asset_0"))

    def test_byte_identical_second_asset_deduplicated_without_double_counting_bytes(self) -> None:
        _, ev_02, brief_02 = _load_sample_case("campaign_01", "case_02")
        registry = Stage2ToolRegistry(
            Stage2ToolContext(ev_02, brief_02, _build_stage1_context_case02(), DATASET_DIR)
        )
        asset3_bytes_len = (
            DATASET_DIR / registry.context.assets_by_id["ad_03:asset_0"].media_path
        ).stat().st_size

        fake_models = _RecordingFakeModels(
            [
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_03:asset_0"}, "c1")]
                ),
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_04:asset_0"}, "c2")]
                ),
                _make_text_response(_build_stage2_markdown_case02()),
            ]
        )
        svc = GeminiStage2ToolLoopService(
            client=SimpleNamespace(models=fake_models),
            model_name="gemini-test",
            load_dotenv_file=False,
        )
        req = Stage2LLMRequest(
            system_instruction="sys",
            user_prompt="usr",
            tool_specs=registry.tool_specs(),
        )
        resp = svc.run_with_tools(req, registry.execute)

        self.assertEqual(len(resp.tool_call_trace), 2)
        e1, e2 = resp.tool_call_trace
        self.assertEqual(e1.visual_inspection_mode, "pixels_attached")
        self.assertEqual(e1.assets_visually_inspected, ("ad_03:asset_0",))
        self.assertEqual(e1.deduplicated_attachment_count, 0)

        self.assertEqual(e2.visual_inspection_mode, "pixels_deduplicated")
        self.assertEqual(e2.deduplicated_attachment_count, 1)
        self.assertEqual(e2.omitted_attachment_count, 0)
        self.assertEqual(e2.attachment_count, 0)
        self.assertEqual(e2.assets_visually_inspected, ("ad_04:asset_0",))

        # Verify cumulative inline media bytes were NOT double-counted in FunctionResponse
        third_call_contents = fake_models.calls[2]["contents"]
        second_tool_resp_part = third_call_contents[-1].parts[0]
        fr_payload = second_tool_resp_part.function_response.response
        self.assertEqual(
            fr_payload["session_media_budget"]["cumulative_attached_bytes"],
            asset3_bytes_len,
        )
        self.assertEqual(len(fr_payload["deduplicated_attachments"]), 1)

    def test_omitted_attachment_on_session_cap_never_counts_as_visually_inspected(self) -> None:
        # Synthetic two distinct 10 MiB-class images hitting the 16 MiB default cap:
        # 9 MiB + 9 MiB = 18 MiB > 16 MiB (DEFAULT_MAX_SESSION_INLINE_MEDIA_BYTES).
        self.assertEqual(DEFAULT_MAX_SESSION_INLINE_MEDIA_BYTES, 16 * 1024 * 1024)
        img_a = b"\xff\xd8\xffA" + (b"\x01" * (9 * 1024 * 1024 - 4))
        img_b = b"\xff\xd8\xffB" + (b"\x02" * (9 * 1024 * 1024 - 4))

        def fake_executor(name: str, args: Any) -> ToolExecutionResult:
            aid = args["asset_id"]
            payload = img_a if aid == "ad_01:asset_0" else img_b
            return ToolExecutionResult(
                tool_name=name,
                status="ok",
                data={
                    "asset_id": aid,
                    "attached_inline": True,
                    "media_bytes_attached": True,
                    "delivery_mode": "inline_bytes",
                },
                provenance={"case_id": "case_02"},
                attachments=(
                    ToolMediaAttachment(
                        data=payload,
                        mime_type="image/jpeg",
                        display_name=f"{aid.replace(':', '_')}.jpg",
                    ),
                ),
                assets_inspected=(aid,),
            )

        fake_models = _RecordingFakeModels(
            [
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_01:asset_0"}, "c1")]
                ),
                _make_tool_call_response(
                    [("retrieve_creative_asset", {"asset_id": "ad_05:asset_0"}, "c2")]
                ),
                _make_text_response(_build_stage2_markdown_case02()),
            ]
        )
        svc = GeminiStage2ToolLoopService(
            client=SimpleNamespace(models=fake_models),
            model_name="gemini-test",
            load_dotenv_file=False,
        )
        req = Stage2LLMRequest(
            system_instruction="sys",
            user_prompt="usr",
            tool_specs=(),
            max_session_inline_media_bytes=DEFAULT_MAX_SESSION_INLINE_MEDIA_BYTES,
        )
        resp = svc.run_with_tools(req, fake_executor)

        e1, e2 = resp.tool_call_trace
        self.assertEqual(e1.visual_inspection_mode, "pixels_attached")
        self.assertEqual(e1.assets_visually_inspected, ("ad_01:asset_0",))
        self.assertEqual(e1.omitted_attachment_count, 0)

        self.assertEqual(e2.omitted_attachment_count, 1)
        self.assertEqual(e2.visual_inspection_mode, "metadata_only")
        self.assertEqual(e2.assets_metadata_inspected, ("ad_05:asset_0",))
        self.assertEqual(e2.assets_visually_inspected, ())
        self.assertEqual(e2.attachment_count, 0)

        meta, visual = summarize_asset_inspections(resp.tool_call_trace)
        self.assertEqual(meta, ("ad_01:asset_0", "ad_05:asset_0"))
        self.assertEqual(visual, ("ad_01:asset_0",))

    def test_rendered_header_and_run_result_distinguish_metadata_vs_visually_inspected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "ws.sqlite"
            contexts_dir = tmp_path / "contexts"
            initialize_empty_workspace(db_path)
            Stage1ContextPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=contexts_dir,
            ).populate_only(campaign_id="campaign_01")
            contexts_dir.mkdir(parents=True, exist_ok=True)
            (contexts_dir / "case_02.md").write_text(
                _build_stage1_context_case02(), encoding="utf-8"
            )

            # ad_01:asset_0 metadata-only; ad_03:asset_0 pixels attached
            fake_models = _RecordingFakeModels(
                [
                    _make_tool_call_response(
                        [
                            ("get_image_details", {"asset_id": "ad_01:asset_0"}, "c1"),
                            ("retrieve_creative_asset", {"asset_id": "ad_03:asset_0"}, "c2"),
                        ]
                    ),
                    _make_text_response(_build_stage2_markdown_case02()),
                ]
            )
            provider = GeminiStage2ToolLoopService(
                client=SimpleNamespace(models=fake_models),
                model_name="gemini-test",
                load_dotenv_file=False,
            )
            pipeline = Stage2AdsPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=contexts_dir,
                tool_calling_provider=provider,
            )
            result = pipeline.run(
                case_id="case_02",
                campaign_id="campaign_01",
                generated_at="2026-01-17T12:00:00Z",
            )

            self.assertEqual(
                result.assets_metadata_inspected, ("ad_01:asset_0", "ad_03:asset_0")
            )
            self.assertEqual(result.assets_visually_inspected, ("ad_03:asset_0",))

            persisted = (contexts_dir / "case_02.md").read_text(encoding="utf-8")
            self.assertIn(
                "- **Creative Assets Metadata-Inspected:** `ad_01:asset_0, ad_03:asset_0`",
                persisted,
            )
            self.assertIn(
                "- **Creative Assets Visually Inspected (Pixels Attached):** `ad_03:asset_0`",
                persisted,
            )


class TestArea1PixelGroundingAndSummaryDisclosureValidator(unittest.TestCase):
    """Area 1.3: Validator Check 1B (pixel-grounding guard) & Check 1C (summary disclosure)."""

    def test_check_1b_fails_when_only_metadata_inspected_and_visual_claims_made(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()
        metadata_only_trace = (
            _make_trace_entry(
                tool_name="get_image_details",
                arguments={"asset_id": "ad_01:asset_0"},
                assets_inspected=("ad_01:asset_0",),
                assets_metadata_inspected=("ad_01:asset_0",),
                assets_visually_inspected=(),
                visual_inspection_mode="metadata_only",
            ),
        )

        bad_claims = [
            "The image displays a family living context with parents near furniture.",
            "Creative `ad_04` features an explicit close-up of a dresser wall strap.",
            "Visual Contrast: high-contrast typography over a warm living-room scene.",
        ]
        for claim in bad_claims:
            with self.subTest(claim=claim):
                md = _build_stage2_markdown_case02(
                    override_bodies={"Creative Analysis": f"For `ad_01`: {claim}"}
                )
                with self.assertRaises(Stage2ValidationError) as cm:
                    validator.validate(
                        md,
                        ev_02,
                        tool_call_trace=metadata_only_trace,
                        dataset_dir=DATASET_DIR,
                    )
                self.assertTrue(
                    any("Pixel-grounding violation" in r for r in cm.exception.reasons),
                    msg=f"Expected pixel-grounding reason, got: {cm.exception.reasons}",
                )

    def test_check_1b_fails_when_zero_images_visually_inspected_without_tool_calls(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()
        md = _build_stage2_markdown_case02(
            override_bodies={
                "Creative Analysis": (
                    "The image displays a bright family living room background for `ad_01`."
                )
            }
        )
        with self.assertRaises(Stage2ValidationError) as cm:
            validator.validate(
                md,
                ev_02,
                tool_call_trace=(),
                dataset_dir=DATASET_DIR,
            )
        self.assertTrue(
            any("zero active-case image assets were visually inspected" in r for r in cm.exception.reasons)
        )

    def test_check_1b_fails_when_different_uninspected_image_visually_described(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()
        # Only ad_01:asset_0 was visually inspected (covers ad_02:asset_0 via SHA-256, NOT ad_05:asset_0)
        partial_trace = (
            _make_trace_entry(
                tool_name="retrieve_creative_asset",
                arguments={"asset_id": "ad_01:asset_0"},
                attachment_count=1,
                attachment_mime_types=("image/jpeg",),
                assets_inspected=("ad_01:asset_0",),
                assets_metadata_inspected=("ad_01:asset_0",),
                assets_visually_inspected=("ad_01:asset_0",),
                visual_inspection_mode="pixels_attached",
            ),
        )
        md = _build_stage2_markdown_case02(
            override_bodies={
                "Creative Analysis": (
                    "`ad_01:asset_0` was visually inspected with pixels attached.\n"
                    "`ad_05:asset_0` features an explicit close-up of a dresser against a white backdrop."
                )
            }
        )
        with self.assertRaises(Stage2ValidationError) as cm:
            validator.validate(
                md,
                ev_02,
                tool_call_trace=partial_trace,
                dataset_dir=DATASET_DIR,
            )
        self.assertTrue(
            any("uninspected image asset/ad" in r and "ad_05" in r for r in cm.exception.reasons),
            msg=f"Unexpected reasons: {cm.exception.reasons}",
        )

    def test_check_1b_passes_when_pixels_attached_directly_or_via_sha256_sibling(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()
        # Pixels attached for ad_03:asset_0 cover byte-identical sibling ad_04:asset_0 when dataset_dir is passed
        trace = (
            _make_trace_entry(
                tool_name="retrieve_creative_asset",
                arguments={"asset_id": "ad_03:asset_0"},
                attachment_count=1,
                attachment_mime_types=("image/jpeg",),
                assets_inspected=("ad_03:asset_0",),
                assets_metadata_inspected=("ad_03:asset_0",),
                assets_visually_inspected=("ad_03:asset_0",),
                visual_inspection_mode="pixels_attached",
            ),
        )
        md = _build_stage2_markdown_case02(
            override_bodies={
                "Creative Analysis": (
                    "`ad_03:asset_0` image displays indoor wall-anchoring furniture framing with clear lighting.\n"
                    "`ad_04:asset_0` is byte-identical to `ad_03:asset_0` and features the same close-up framing."
                )
            }
        )
        res = validator.validate(
            md,
            ev_02,
            tool_call_trace=trace,
            dataset_dir=DATASET_DIR,
        )
        self.assertTrue(res.is_valid)

    def test_check_1b_passes_when_no_pixels_and_unavailability_honestly_disclosed(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()
        metadata_only_trace = (
            _make_trace_entry(
                tool_name="get_image_details",
                arguments={"asset_id": "ad_01:asset_0"},
                assets_inspected=("ad_01:asset_0",),
                assets_metadata_inspected=("ad_01:asset_0",),
                assets_visually_inspected=(),
                visual_inspection_mode="metadata_only",
            ),
        )
        md = _build_stage2_markdown_case02(
            override_bodies={
                "Creative Analysis": (
                    "Only technical image metadata was retrieved for `ad_01:asset_0` (metadata-only, "
                    "zero pixels attached). Therefore the image was not visually inspected; no visual "
                    "depiction is claimed, and visual style or lighting remains unavailable."
                )
            }
        )
        res = validator.validate(
            md,
            ev_02,
            tool_call_trace=metadata_only_trace,
            dataset_dir=DATASET_DIR,
        )
        self.assertTrue(res.is_valid)

    def test_check_1c_fails_without_precomputed_summary_disclosure_and_passes_with_it(
        self,
    ) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()
        summary_trace = (
            _make_trace_entry(
                tool_name="get_ad_creative_summary",
                arguments={"ad_id": "ad_01"},
            ),
        )

        # Missing disclosure -> FAIL
        md_no_disclosure = _build_stage2_markdown_case02(
            override_bodies={
                "Risks and Uncertainties": (
                    "No direct A/B tests exist as of `2026-01-17`, and `secondary-report_08` "
                    "and `secondary-report_19` remain pending settlement until `2026-01-18`."
                )
            }
        )
        with self.assertRaises(Stage2ValidationError) as cm:
            validator.validate(
                md_no_disclosure,
                ev_02,
                tool_call_trace=summary_trace,
                dataset_dir=DATASET_DIR,
            )
        self.assertTrue(
            any("precomputed_creative_summary_available=false" in r for r in cm.exception.reasons)
        )

        # Both accepted disclosure forms -> PASS
        for disclosure in (
            "Tool output confirms `precomputed_creative_summary_available=false` for `ad_01`.",
            "Catalog review confirms no precomputed creative summaries are available for `ad_01`.",
        ):
            with self.subTest(disclosure=disclosure):
                md_disclosed = _build_stage2_markdown_case02(
                    override_bodies={
                        "Risks and Uncertainties": (
                            f"Pending reports settle `2026-01-18`. {disclosure}"
                        )
                    }
                )
                res = validator.validate(
                    md_disclosed,
                    ev_02,
                    tool_call_trace=summary_trace,
                    dataset_dir=DATASET_DIR,
                )
                self.assertTrue(res.is_valid)


# =============================================================================
# AREA 2: Causal Reasoning Rules
# =============================================================================


class TestArea2CausalReasoningRules(unittest.TestCase):
    """Area 2: A/B classifier, Part 4 A/B status, and validator causal checks."""

    def test_ab_test_classifier_rejects_empty_single_arm_non_randomized_confounded_and_unfixed(
        self,
    ) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        self.assertEqual(ev_02.direct_ab_tests, ())
        self.assertFalse(has_valid_direct_ab_test(ev_02))

        invalid_groups = {
            "single_arm_incomplete": _make_synthetic_ab_group(
                distinct_arm_count=1,
                is_multi_arm_complete=False,
            ),
            "non_randomized_assignment": _make_synthetic_ab_group(
                assignment_method="Non-randomized manual placement across scopes",
            ),
            "observational_assignment": _make_synthetic_ab_group(
                assignment_method="Observational before-and-after comparison",
            ),
            "multi_variable_confounded": _make_synthetic_ab_group(
                changed_element="Multi-variable bundled changes across copy, image, and audience",
            ),
            "held_fixed_none": _make_synthetic_ab_group(
                held_fixed="none",
            ),
            "held_fixed_empty": _make_synthetic_ab_group(
                held_fixed="",
            ),
        }
        for label, grp in invalid_groups.items():
            with self.subTest(case=label):
                self.assertFalse(is_ab_test_group_valid_controlled(grp))
                ev_with_grp = replace(ev_02, direct_ab_tests=(grp,))
                self.assertFalse(has_valid_direct_ab_test(ev_with_grp))

    def test_ab_test_classifier_accepts_valid_multi_arm_randomized_case_01_ab_test(self) -> None:
        _, ev_01, _ = _load_sample_case("campaign_03", "case_01")
        self.assertEqual(len(ev_01.direct_ab_tests), 1)
        grp = ev_01.direct_ab_tests[0]
        self.assertEqual(grp.comparison_id, "ab-test_01")
        self.assertTrue(is_ab_test_group_valid_controlled(grp))
        self.assertTrue(has_valid_direct_ab_test(ev_01))

    def test_prompt_part4_ab_test_status_for_zero_tests_confounded_and_valid_cases(self) -> None:
        foundation_02, ev_02, brief_02 = _load_sample_case("campaign_01", "case_02")
        reg_02 = Stage2ToolRegistry(
            Stage2ToolContext(ev_02, brief_02, _build_stage1_context_case02(), DATASET_DIR)
        )
        builder = Stage2PromptBuilder()

        # 0-A/B-test case
        req_zero = builder.build(
            foundation_02,
            _build_stage1_context_case02(),
            ev_02,
            reg_02.tool_specs(),
            dataset_dir=DATASET_DIR,
        )
        self.assertIn(
            "**Direct A/B Tests Visible:** 0 — NO randomized controlled experiments exist",
            req_zero.user_prompt,
        )

        # Confounded / incomplete A/B comparison
        confounded_grp = _make_synthetic_ab_group(
            comparison_id="ab-test_confounded",
            changed_element="Multi-variable changes to copy and visual",
            held_fixed="none",
        )
        ev_confounded = replace(ev_02, direct_ab_tests=(confounded_grp,))
        req_conf = builder.build(
            foundation_02,
            _build_stage1_context_case02(),
            ev_confounded,
            reg_02.tool_specs(),
            dataset_dir=DATASET_DIR,
        )
        self.assertIn(
            "ZERO valid non-confounded multi-arm controlled direct A/B tests exist",
            req_conf.user_prompt,
        )
        self.assertIn("`ab-test_confounded`", req_conf.user_prompt)
        self.assertIn("NO (incomplete/confounded — DO NOT isolate causality)", req_conf.user_prompt)

        # Valid controlled multi-arm A/B test (case_01)
        foundation_01, ev_01, brief_01 = _load_sample_case("campaign_03", "case_01")
        reg_01 = Stage2ToolRegistry(
            Stage2ToolContext(ev_01, brief_01, "# Stage 1", DATASET_DIR)
        )
        req_valid = builder.build(
            foundation_01,
            "# Stage 1",
            ev_01,
            reg_01.tool_specs(),
            dataset_dir=DATASET_DIR,
        )
        self.assertIn("`ab-test_01`", req_valid.user_prompt)
        self.assertIn("YES (valid controlled)", req_valid.user_prompt)

    def test_validator_causal_checks_fail_on_unhedged_causal_claims_zero_ab_and_confounded(
        self,
    ) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        confounded_grp = _make_synthetic_ab_group(
            comparison_id="ab-test_confounded",
            assignment_method="Observational non-randomized comparison",
            changed_element="Multi-variable creative and copy changes",
            held_fixed="none",
        )
        ev_confounded = replace(ev_02, direct_ab_tests=(confounded_grp,))
        validator = Stage2ContextValidator()

        prohibited_causal_phrases = [
            "Comparing `ad_01` and `ad_02`, the copy change isolates the effect of removing model verification messaging.",
            "Depicting the dresser anchor clarified the specific product use-case and lowered the rejection rate to 5.00%.",
            "For `ad_04`, pairing that copy with a dresser photo lowered the rejection rate.",
            "Comparing `ad_03` and `ad_04` provides a natural experiment on creative performance.",
            "The spread across scopes proves causation between copy wording and rejection rate.",
            "On `delivery_05`, the broad framing caused higher rejection rates.",
        ]

        for env_label, ev in (("zero_ab_case_02", ev_02), ("confounded_only", ev_confounded)):
            for phrase in prohibited_causal_phrases:
                with self.subTest(evidence=env_label, phrase=phrase):
                    md = _build_stage2_markdown_case02(
                        override_bodies={
                            "Relationship Between Creative and Performance": phrase
                        }
                    )
                    with self.assertRaises(Stage2ValidationError) as cm:
                        validator.validate(md, ev)
                    self.assertTrue(
                        any("Unsupported causal claim" in r for r in cm.exception.reasons),
                        msg=f"Expected causal violation for {phrase!r}, got: {cm.exception.reasons}",
                    )

    def test_validator_causal_checks_pass_on_observational_negated_and_hedged_wording(
        self,
    ) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()

        acceptable_statements = [
            "Lower rejection rates on `ad_05` were associated with concise anchoring copy and co-occurred with scope differences observed alongside `delivery_06`.",
            "Because zero controlled experiments exist, this comparison cannot isolate the effect of copy wording and does not prove causation.",
            "Specific copy framing may have contributed to lower rejection rates; this hypothesized link is observational only.",
        ]
        for stmt in acceptable_statements:
            with self.subTest(statement=stmt):
                md = _build_stage2_markdown_case02(
                    override_bodies={"Relationship Between Creative and Performance": stmt}
                )
                res = validator.validate(md, ev_02)
                self.assertTrue(res.is_valid)

    def test_validator_causal_checks_pass_on_valid_controlled_ab_test_case_01(self) -> None:
        _, ev_01, _ = _load_sample_case("campaign_03", "case_01")
        validator = Stage2ContextValidator()
        md = _build_stage2_markdown_case01()
        res = validator.validate(md, ev_01)
        self.assertTrue(res.is_valid)


# =============================================================================
# AREA 3: Factual Accuracy (General, Zero case_02 Hardcoding)
# =============================================================================


class TestArea3FactualAccuracyAndPipelineIntegrity(unittest.TestCase):
    """Area 3: Part 4 ground-truth tables, Checks 3A/3B/3C, and E2E pipeline rejection."""

    def test_prompt_part4_table_a_and_table_b_ground_truth_and_as_of_exclusion(self) -> None:
        foundation, ev_02, brief_02 = _load_sample_case("campaign_01", "case_02")
        reg = Stage2ToolRegistry(
            Stage2ToolContext(ev_02, brief_02, _build_stage1_context_case02(), DATASET_DIR)
        )
        req = Stage2PromptBuilder().build(
            foundation,
            _build_stage1_context_case02(),
            ev_02,
            reg.tool_specs(),
            dataset_dir=DATASET_DIR,
        )
        prompt = req.user_prompt

        # Table A header & required columns
        self.assertIn(
            "### Deterministic Delivery, Engagement, Funnel, Outcome & Secondary Metric Table (as_of <= 2026-01-17)",
            prompt,
        )
        self.assertIn(
            "| delivery_id | ad_id | scope_id | eligibility | delivery_date | spend | impressions | clicks | CTR | funnel_events (report_id, count, reported_on) | primary_outcomes (report_id, count, reported_on, CPO) | secondary_metric (report_id, status, num/den, rate, reported_on, settles_on) |",
            prompt,
        )

        # Spot-check distinct delivery_date vs reported_on & settles_on in Table A
        self.assertIn(
            "| `delivery_20` | `ad_03` | `scope_35` | Ineligible (0) | `2026-01-05` |",
            prompt,
        )
        self.assertIn(
            "`outcome-report_40` (confirmed_eligible_kit_request=30, reported_on=2026-01-08, status=available, CPO=$2.10)",
            prompt,
        )
        self.assertIn(
            "`secondary-report_08` (kit_request_rejection_rate, status=pending, null/17=null, reported_on=2026-01-17, settles_on=2026-01-18)",
            prompt,
        )
        self.assertIn(
            "| `delivery_14` | `ad_03` | `scope_64` | Ineligible (0) | `2026-01-06` |",
            prompt,
        )

        # Post-as_of reports strictly excluded from Part 4
        self.assertNotIn("secondary-report_09", prompt)
        self.assertNotIn("secondary-report_20", prompt)

        # Table B header & aggregated per-ad metrics
        self.assertIn(
            "### Per-Ad Aggregated Delivery & Engagement Summary (Direct Deliveries, as_of <= 2026-01-17)",
            prompt,
        )
        self.assertIn(
            "| ad_id | direct_deliveries | total_spend | total_impressions | total_clicks | aggregate_CTR | funnel_event_totals | confirmed_primary_outcomes |",
            prompt,
        )
        self.assertIn(
            "| `ad_05` | `delivery_06`, `delivery_11`, `delivery_15`, `delivery_22` | $249.00 | 26950 | 576 | 2.14% | kit_request_started=157 | 90 (aggregate CPO=$2.77) |",
            prompt,
        )
        self.assertIn(
            "| `ad_03` | `delivery_08`, `delivery_14`, `delivery_19`, `delivery_20` | $236.00 | 30615 | 515 | 1.68% | kit_request_started=164 | 72 (aggregate CPO=$3.28) |",
            prompt,
        )

    def test_check_3a_fails_on_single_delivery_ad_scope_and_report_mismatches(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()

        bad_rows = {
            "wrong_ad_on_delivery_14": (
                "| delivery_id | ad_id | scope_id | eligibility |\n"
                "|---|---|---|---|\n"
                "| `delivery_14` | `ad_04` | `scope_64` | Ineligible (0) |"
            ),
            "wrong_scope_on_delivery_14": (
                "| delivery_id | ad_id | scope_id | eligibility |\n"
                "|---|---|---|---|\n"
                "| `delivery_14` | `ad_03` | `scope_54` | Ineligible (0) |"
            ),
            "swapped_outcome_report_on_delivery_14": (
                "| delivery_id | ad_id | primary_outcome |\n"
                "|---|---|---|\n"
                "| `delivery_14` | `ad_03` | `outcome-report_40` |"
            ),
            "swapped_secondary_report_on_delivery_14": (
                "| delivery_id | ad_id | secondary_report |\n"
                "|---|---|---|\n"
                "| `delivery_14` | `ad_03` | `secondary-report_08` |"
            ),
        }
        for label, table_md in bad_rows.items():
            with self.subTest(case=label):
                md = _build_stage2_markdown_case02(
                    override_bodies={
                        "Historical Performance Findings": (
                            f"Delivery breakdown for `case_02`:\n\n{table_md}"
                        )
                    }
                )
                with self.assertRaises(Stage2ValidationError) as cm:
                    validator.validate(md, ev_02)
                self.assertTrue(
                    any("Factual table row mismatch" in r for r in cm.exception.reasons),
                    msg=f"Expected table row mismatch for {label}, got: {cm.exception.reasons}",
                )

    def test_check_3c_fails_on_eligibility_label_flip_in_single_delivery_rows(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()

        # delivery_14 is on scope_64 (eligible=0); delivery_06 is on scope_54 (eligible=1)
        flipped_tables = {
            "ineligible_marked_eligible": (
                "| delivery_id | ad_id | scope_id | eligibility |\n"
                "|---|---|---|---|\n"
                "| `delivery_14` | `ad_03` | `scope_64` | Eligible (1) |"
            ),
            "eligible_marked_ineligible": (
                "| delivery_id | ad_id | scope_id | eligibility |\n"
                "|---|---|---|---|\n"
                "| `delivery_06` | `ad_05` | `scope_54` | Ineligible (0) |"
            ),
        }
        for label, table_md in flipped_tables.items():
            with self.subTest(case=label):
                md = _build_stage2_markdown_case02(
                    override_bodies={
                        "Historical Performance Findings": (
                            f"Delivery eligibility audit:\n\n{table_md}"
                        )
                    }
                )
                with self.assertRaises(Stage2ValidationError) as cm:
                    validator.validate(md, ev_02)
                self.assertTrue(
                    any("Factual eligibility mismatch" in r for r in cm.exception.reasons),
                    msg=f"Expected eligibility mismatch for {label}, got: {cm.exception.reasons}",
                )

    def test_check_3a_3c_pass_on_accurate_single_delivery_and_multi_delivery_summary_rows(
        self,
    ) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()

        valid_tables = (
            "Single-delivery breakdown and per-ad summary:\n\n"
            "| delivery_id | ad_id | scope_id | eligibility | outcome | secondary |\n"
            "|---|---|---|---|---|---|\n"
            "| `delivery_06` | `ad_05` | `scope_54` | Eligible (1) | `outcome-report_12` | `secondary-report_07` |\n"
            "| `delivery_14` | `ad_03` | `scope_64` | Ineligible (0) | `outcome-report_28` | `secondary-report_16` |\n\n"
            "| ad_id | direct_deliveries | total_spend | eligible_and_ineligible_scopes |\n"
            "|---|---|---:|---|\n"
            "| `ad_03` | `delivery_08`, `delivery_14`, `delivery_19`, `delivery_20` | $236.00 | `scope_54`, `scope_40` (Eligible (1)); `scope_64`, `scope_35` (Ineligible (0)) |"
        )
        md = _build_stage2_markdown_case02(
            override_bodies={"Historical Performance Findings": valid_tables}
        )
        res = validator.validate(md, ev_02)
        self.assertTrue(res.is_valid)

    def test_check_3b_fails_on_delivery_date_conflation_and_wrong_settles_on_date(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()

        date_error_cases = [
            (
                "reported_in_delivery_date_conflation",
                "Outcomes on `delivery_20` were reported in `outcome-report_40` on `2026-01-05`.",
                "delivery-date conflation",
            ),
            (
                "parenthetical_delivery_date_conflation",
                "Delivery `delivery_20` produced 30 outcomes in `outcome-report_40` (reported `2026-01-05`).",
                "delivery-date conflation",
            ),
            (
                "wrong_settles_on_start_of_line",
                "`secondary-report_08` settles `2026-01-19` after the as_of cutoff.",
                "Factual settlement date mismatch",
            ),
            (
                "wrong_settles_on_mid_sentence",
                "Pending report `secondary-report_08` settles `2026-01-19` after the as_of cutoff.",
                "Factual settlement date mismatch",
            ),
        ]
        for label, sentence, expected_substr in date_error_cases:
            with self.subTest(case=label):
                md = _build_stage2_markdown_case02(
                    override_bodies={"Historical Performance Findings": sentence}
                )
                with self.assertRaises(Stage2ValidationError) as cm:
                    validator.validate(md, ev_02)
                self.assertTrue(
                    any(expected_substr in r for r in cm.exception.reasons),
                    msg=(
                        f"Expected substring {expected_substr!r} in validation reasons "
                        f"for {label}, got: {cm.exception.reasons}"
                    ),
                )

    def test_check_3b_passes_when_reported_on_settles_on_and_delivery_date_accurate(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()
        md = _build_stage2_markdown_case02(
            override_bodies={
                "Historical Performance Findings": (
                    "`delivery_20` ran on delivery_date `2026-01-05` and its 30 confirmed "
                    "outcomes were reported in `outcome-report_40` on `2026-01-08` "
                    "(`outcome-report_40` (reported `2026-01-08`)). Pending secondary report "
                    "`secondary-report_08` (reported `2026-01-17`) settles `2026-01-18`."
                )
            }
        )
        res = validator.validate(md, ev_02)
        self.assertTrue(res.is_valid)

    def test_end_to_end_pipeline_rejects_defective_llm_output_preserving_stage1_on_disk(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "ws.sqlite"
            contexts_dir = tmp_path / "contexts"
            initialize_empty_workspace(db_path)
            Stage1ContextPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=contexts_dir,
            ).populate_only(campaign_id="campaign_01")
            contexts_dir.mkdir(parents=True, exist_ok=True)
            context_path = contexts_dir / "case_02.md"
            stage1_text = _build_stage1_context_case02()
            context_path.write_text(stage1_text, encoding="utf-8")
            sha_before = hashlib.sha256(context_path.read_bytes()).hexdigest()

            # Defective LLM output combining factual, causal, and pixel-grounding errors
            defective_output = _build_stage2_markdown_case02(
                override_bodies={
                    "Historical Performance Findings": (
                        "| delivery_id | ad_id | scope_id | eligibility |\n"
                        "|---|---|---|---|\n"
                        "| `delivery_14` | `ad_04` | `scope_64` | Eligible (1) |\n\n"
                        "Outcomes were reported in `outcome-report_40` on `2026-01-05`."
                    ),
                    "Creative Analysis": (
                        "The image displays a bright family living room for `ad_01:asset_0`."
                    ),
                    "Relationship Between Creative and Performance": (
                        "The copy change isolates the effect of removing model verification messaging."
                    ),
                }
            )

            # Metadata-only tool call (zero pixels attached) followed by defective final output
            fake_models = _RecordingFakeModels(
                [
                    _make_tool_call_response(
                        [("get_image_details", {"asset_id": "ad_01:asset_0"}, "c1")]
                    ),
                    _make_text_response(defective_output),
                ]
            )
            provider = GeminiStage2ToolLoopService(
                client=SimpleNamespace(models=fake_models),
                model_name="gemini-test",
                load_dotenv_file=False,
            )
            pipeline = Stage2AdsPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=contexts_dir,
                tool_calling_provider=provider,
            )

            with self.assertRaises(Stage2ValidationError) as cm:
                pipeline.run(case_id="case_02", campaign_id="campaign_01")

            reasons_joined = " ".join(cm.exception.reasons)
            self.assertIn("Pixel-grounding violation", reasons_joined)
            self.assertIn("Unsupported causal claim", reasons_joined)
            self.assertIn("Factual table row mismatch", reasons_joined)
            self.assertIn("Factual eligibility mismatch", reasons_joined)
            self.assertIn("Factual report date mismatch", reasons_joined)

            # Stage 1 file on disk must be untouched byte-for-byte
            sha_after = hashlib.sha256(context_path.read_bytes()).hexdigest()
            self.assertEqual(sha_after, sha_before)
            self.assertEqual(context_path.read_text(encoding="utf-8"), stage1_text)


# =============================================================================
# AREA 4: Stage 2 Decision Boundary
# =============================================================================


class TestArea4Stage2DecisionBoundary(unittest.TestCase):
    """Area 4: Prompt boundary rules, decision labels, and prescriptive unallocated clauses."""

    def test_prompt_prohibits_decision_labels_and_prescribes_neutral_analytical_labels(
        self,
    ) -> None:
        foundation, ev_02, brief_02 = _load_sample_case("campaign_01", "case_02")
        reg = Stage2ToolRegistry(
            Stage2ToolContext(ev_02, brief_02, _build_stage1_context_case02(), DATASET_DIR)
        )
        req = Stage2PromptBuilder().build(
            foundation,
            _build_stage1_context_case02(),
            ev_02,
            reg.tool_specs(),
            dataset_dir=DATASET_DIR,
        )

        for target in (req.system_instruction, req.user_prompt):
            self.assertIn("Primary Recommendation", target)
            self.assertIn("Recommended Winner", target)
            self.assertIn("must remain unallocated", target)
            self.assertIn("Top Qualifying Candidate", target)
            self.assertIn("Eligible-Scope Capacity Ceiling", target)

    def test_validator_fails_on_prohibited_decision_oriented_labels(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()

        prohibited_labels = [
            "**Primary Recommendation: `ad_05`** based on `delivery_06`.",
            "**Primary Recommendation:** ad_04 on eligible scopes.",
            "#### Primary Recommendation\n\n`ad_05` shows the lowest observed CPO on `scope_54`.",
            "Recommended Winner: ad_05 for `case_02`.",
            "Booking Decision: ad_04 on `scope_40`.",
        ]
        for snippet in prohibited_labels:
            with self.subTest(snippet=snippet):
                md = _build_stage2_markdown_case02(
                    override_bodies={"Promising Advertisements": snippet}
                )
                with self.assertRaises(Stage2ValidationError) as cm:
                    validator.validate(md, ev_02)
                self.assertTrue(
                    any("decision-oriented label" in r for r in cm.exception.reasons),
                    msg=f"Expected decision-label violation for {snippet!r}, got: {cm.exception.reasons}",
                )

    def test_validator_fails_on_prescriptive_unallocated_directives_including_after_and(
        self,
    ) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()

        prohibited_directives = [
            "The $17.00 gap cannot be absorbed by eligible inventory and must remain unallocated.",
            "Any excess budget above eligible scope caps should remain unallocated.",
            "Budget beyond eligible capacity must be left unallocated for `case_02`.",
        ]
        for snippet in prohibited_directives:
            with self.subTest(snippet=snippet):
                md = _build_stage2_markdown_case02(
                    override_bodies={"Promising Advertisements": snippet}
                )
                with self.assertRaises(Stage2ValidationError) as cm:
                    validator.validate(md, ev_02)
                self.assertTrue(
                    any("prescriptive unallocated-budget directive" in r for r in cm.exception.reasons),
                    msg=f"Expected prescriptive unallocated violation for {snippet!r}, got: {cm.exception.reasons}",
                )

    def test_validator_passes_on_neutral_labels_negated_meta_rules_and_goal_quotes(self) -> None:
        _, ev_02, _ = _load_sample_case("campaign_01", "case_02")
        validator = Stage2ContextValidator()

        acceptable_bodies = [
            (
                "**Top Qualifying Candidate:** `ad_05` (`delivery_06`). "
                "**Runner-Up Qualifying Candidate:** `ad_04` (`delivery_16`). "
                "**Eligible-Scope Capacity Ceiling:** total eligible scope capacity ($154.00) "
                "is $17.00 below the $171.00 case budget."
            ),
            (
                'Stage 2 analytical notes never write "Primary Recommendation:" and '
                'never write "must remain unallocated" because budgeting belongs downstream.'
            ),
            (
                "Per GOAL.md governance: Leaving budget unallocated is valid when the evidence "
                "does not justify further investment; downstream planning evaluates final spend."
            ),
        ]
        for body in acceptable_bodies:
            with self.subTest(body=body):
                md = _build_stage2_markdown_case02(
                    override_bodies={"Promising Advertisements": body}
                )
                res = validator.validate(md, ev_02)
                self.assertTrue(res.is_valid)


if __name__ == "__main__":
    unittest.main()
