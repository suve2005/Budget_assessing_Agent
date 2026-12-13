"""Independent verification suite for Step 2 — Stage 1: LLM-Based Case Context Preparation.

Covers all 14 Section 10 verification criteria using dataset/sample_marketing_requests.csv
only and mocked LLM providers/SDK clients. All SQLite writes and generated context files
live strictly inside tempfile.TemporaryDirectory() so live workspace/current_campaign.sqlite,
workspace/contexts/, dataset/, and output.csv are never mutated.
"""

from __future__ import annotations

import ast
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"
STAGE1_PKG_DIR = CODE_DIR / "stage1_context"
STAGE1_CLI_SCRIPT = CODE_DIR / "run_stage1_context.py"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import (  # noqa: E402
    WORKSPACE_TABLE_ORDER,
    AbTestRecord,
    AdLimitRecord,
    AdMediaAsset,
    AdRecord,
    CampaignBrief,
    CampaignDataBundle,
    CaseRequest,
    CaseScopeRecord,
    DatasetReader,
    DeliveryRecord,
    OutcomeReportRecord,
    SecondaryReportRecord,
    SupportingDataSource,
    VideoSegmentMetricRecord,
    WorkspaceSchemaError,
    connect_workspace,
    initialize_empty_workspace,
    inspect_workspace_schema,
)
from stage1_context import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    REQUIRED_CONTEXT_SECTIONS,
    SAMPLE_REQUESTS_FILENAME,
    CampaignBriefProcessor,
    CaseEvidenceBundle,
    CaseNotFoundError,
    CaseSelector,
    ContextFileExistsError,
    ContextValidationError,
    ContextValidator,
    ContextWriter,
    EvidenceRetriever,
    GeminiLLMService,
    LLMAPIError,
    LLMConfigurationError,
    LLMProvider,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMResponseFormatError,
    LLMTimeoutError,
    SampleCampaignPreparer,
    Stage1ContextError,
    Stage1ContextPipeline,
    Stage1PromptBuilder,
    WorkspaceConflictError,
    WorkspaceManager,
    WorkspaceNotPopulatedError,
)

_MODULE_TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
_DOTENV_PATCHER: Any = None


def setUpModule() -> None:
    """Isolate unit tests from any developer-local <repo_root>/.env file."""
    global _MODULE_TMP_DIR, _DOTENV_PATCHER
    _MODULE_TMP_DIR = tempfile.TemporaryDirectory()
    nonexistent_dotenv = Path(_MODULE_TMP_DIR.name) / "nonexistent.env"
    _DOTENV_PATCHER = patch.object(
        GeminiLLMService,
        "_DEFAULT_DOTENV_PATH",
        nonexistent_dotenv,
    )
    _DOTENV_PATCHER.start()


def tearDownModule() -> None:
    """Restore GeminiLLMService._DEFAULT_DOTENV_PATH and clean up temp dir."""
    global _MODULE_TMP_DIR, _DOTENV_PATCHER
    if _DOTENV_PATCHER is not None:
        _DOTENV_PATCHER.stop()
        _DOTENV_PATCHER = None
    if _MODULE_TMP_DIR is not None:
        _MODULE_TMP_DIR.cleanup()
        _MODULE_TMP_DIR = None


def _valid_case02_markdown(
    *,
    extra_promising: str = "",
    extra_decision: str = "",
    omit_section: str | None = None,
    swap_sections: tuple[str, str] | None = None,
    override_bodies: dict[str, str] | None = None,
) -> str:
    """Build a realistic, grounded, non-decision Stage 1 Markdown response for case_02."""
    sections: dict[str, str] = {
        "Case Understanding": (
            "Case `case_02` under `campaign_01` evaluates historical performance as of `2026-01-17` "
            "ahead of the `2026-01-20` decision deadline. The available case budget is `$171.00`, "
            "optimizing `cost_per_outcome` on `confirmed_eligible_kit_request` while holding "
            "`kit_request_rejection_rate <= 8%`."
        ),
        "Campaign Understanding": (
            "Per `campaign_briefs/ikea.md`, the campaign promotes IKEA kitchen design consultation "
            "and sample kit requests. Qualifying outcomes are confirmed eligible kit requests "
            "rather than top-of-funnel clicks or impressions."
        ),
        "Evidence Findings": (
            "Across the 20 visible historical deliveries up to `2026-01-17`, eligible scopes "
            "`scope_40` and `scope_54` produced qualifying `confirmed_eligible_kit_request` "
            "outcomes while ineligible scopes `scope_35` and `scope_64` remain non-bookable "
            "historical context. Historical spend records (for example `$75.00` prior spend across "
            "observed rows) show distinct efficiency across `ad_01`, `ad_02`, `ad_03`, `ad_04`, "
            "and `ad_05`."
        ),
        "Promising Advertisements": (
            "Based on observed qualifying outcomes in eligible scopes `scope_40` and `scope_54`, "
            "`ad_04` (supported by `delivery_07` and `delivery_17`) and `ad_01` demonstrate strong "
            "historical cost-per-outcome efficiency compared with other observed creatives. "
            "However, `ad_04` secondary quality verification on `delivery_07` and `delivery_17` "
            "is still pending settlement on `2026-01-18`. " + extra_promising
        ).strip(),
        "Eligibility and Spending Constraints": (
            "Only `scope_40` and `scope_54` are eligible (`eligible=1`) with scope-level caps "
            "(such as `$77.00` cap notes where applicable), whereas `scope_35` and `scope_64` have "
            "`eligible=0` and are strictly non-bookable. No active `ad_limits` rows are visible "
            "on or before `2026-01-17`."
        ),
        "Secondary Metric Assessment": (
            "Eighteen visible secondary reports have settled values (`status=available`), while "
            "`secondary-report_08` (on `delivery_07`) and `secondary-report_19` (on `delivery_17`) "
            "are `pending` as of `2026-01-17` with `numerator=null` and `settles_on=2026-01-18`, "
            "which falls on or before the `2026-01-20` deadline. Pending reports cannot be treated "
            "as confirmed passes."
        ),
        "Risks and Uncertainties": (
            "Primary uncertainty centers on pending rejection-rate settlement for `delivery_07` "
            "(`secondary-report_08`) and `delivery_17` (`secondary-report_19`), plus the absence "
            "of controlled A/B tests visible on or before `2026-01-17`."
        ),
        "Decision Considerations": (
            "Downstream Stage 2 decision-making should weigh settled efficiency on eligible scopes "
            "`scope_40` and `scope_54` against the pending secondary metric settlement on "
            "`2026-01-18`. Stage 1 provides analytical preparation only and must not allocate "
            "$77 to ad_04 or leave $17 unallocated. " + extra_decision
        ).strip(),
        "Evidence References": (
            "- Brief: `campaign_briefs/ikea.md`\n"
            "- Case & Campaign: `case_02`, `campaign_01`\n"
            "- Eligible Scopes: `scope_40`, `scope_54`\n"
            "- Ineligible Scopes: `scope_35`, `scope_64`\n"
            "- Referenced Ads: `ad_01`, `ad_04`\n"
            "- Deliveries & Pending Secondary Reports: `delivery_07`, `delivery_17`, "
            "`secondary-report_08`, `secondary-report_19`"
        ),
    }

    if override_bodies:
        sections.update(override_bodies)

    order = list(REQUIRED_CONTEXT_SECTIONS)
    if omit_section is not None and omit_section in order:
        order.remove(omit_section)
    if swap_sections is not None:
        a, b = swap_sections
        ia, ib = order.index(a), order.index(b)
        order[ia], order[ib] = order[ib], order[ia]

    blocks = [f"## {heading}\n\n{sections[heading]}" for heading in order]
    return "\n\n".join(blocks) + "\n"


class _RecordingMockProvider:
    """Deterministic in-memory LLMProvider double recording every request."""

    def __init__(
        self,
        responses: list[LLMResponse | Exception],
        *,
        model_name: str = DEFAULT_GEMINI_MODEL,
        provider_name: str = "gemini",
    ) -> None:
        self._responses: list[LLMResponse | Exception] = list(responses)
        self._model_name = model_name
        self._provider_name = provider_name
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("Mock provider received more calls than configured responses.")
        outcome = self._responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeGeminiModels:
    """Fake google-genai client.models surface for testing GeminiLLMService."""

    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes: list[object] = list(outcomes)
        self.calls: list[dict[str, object]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: object,
        config: object,
    ) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._outcomes:
            raise AssertionError("Fake Gemini SDK received more calls than expected.")
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeGeminiClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.models = _FakeGeminiModels(outcomes)


class _FakeAPIException(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        status_code: int | None = None,
        status: str | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        if status is not None:
            self.status = status


def _make_fake_sdk_response(
    text: object,
    *,
    prompt_tokens: int | None = 1200,
    output_tokens: int | None = 450,
    total_tokens: int | None = 1650,
    finish_reason: str | None = "STOP",
) -> SimpleNamespace:
    usage = SimpleNamespace(
        prompt_token_count=prompt_tokens,
        candidates_token_count=output_tokens,
        total_token_count=total_tokens,
    )
    candidates = [SimpleNamespace(finish_reason=finish_reason)] if finish_reason else []
    return SimpleNamespace(text=text, usage_metadata=usage, candidates=candidates)


def _populate_synthetic_boundary_workspace(db_path: Path) -> None:
    """Populate a disposable SQLite workspace testing <, ==, and > as_of across all 6 dated tables."""
    initialize_empty_workspace(db_path)
    as_of = "2026-05-10"
    deadline = "2026-05-15"
    bundle = CampaignDataBundle(
        campaign_id="campaign_syn",
        request_dataset=SAMPLE_REQUESTS_FILENAME,
        brief=CampaignBrief(
            campaign_id="campaign_syn",
            brand_slug="synbrand",
            title="Synthetic Boundary Campaign",
            brief_path="campaign_briefs/synbrand.md",
            brief_markdown="# Synthetic Boundary Campaign\n",
            about_section="Synthetic about text for boundary verification.",
            success_criteria_section="Synthetic success criteria text.",
            budget_section=(
                "- **Total budget** USD 1000.\n"
                "- **Testing allowance** Up to USD 200.\n"
                "- **Decision deadline** Within 5 days of cutoff.\n"
            ),
        ),
        cases=(
            CaseRequest(
                case_id="syn_case_01",
                campaign_id="campaign_syn",
                question="Evaluate settled performance across boundary dates.",
                as_of=as_of,
                decision_deadline=deadline,
                budget_usd=250.0,
                objective="cost_per_outcome",
                success_event="purchase",
                outcome_value_usd=None,
                incentive_cost_usd=None,
                secondary_metric="refund_rate",
                secondary_operator="<=",
                secondary_limit_pct=10.0,
            ),
        ),
        supporting_data_sources=(
            SupportingDataSource(
                source_key="campaign_syn:request_csv:sample",
                campaign_id="campaign_syn",
                source_type="request_csv",
                source_name=SAMPLE_REQUESTS_FILENAME,
                relative_path=SAMPLE_REQUESTS_FILENAME,
                exists_on_disk=True,
                record_count=1,
                notes="synthetic",
            ),
        ),
        ads=(
            AdRecord(
                ad_id="syn_ad_01",
                campaign_id="campaign_syn",
                ad_copy="Synthetic ad 1 copy",
                cta="Buy Now",
                media_path="media/syn_1.mp4",
                ad_source="campaign",
                brand="SynBrand",
            ),
            AdRecord(
                ad_id="syn_ad_02",
                campaign_id="campaign_syn",
                ad_copy="Synthetic ad 2 copy",
                cta="Shop Now",
                media_path="media/syn_2.mp4",
                ad_source="campaign",
                brand="SynBrand",
            ),
        ),
        ad_media_assets=(
            AdMediaAsset("syn_ad_01", 0, "media/syn_1.mp4", "video", ".mp4"),
            AdMediaAsset("syn_ad_02", 0, "media/syn_2.mp4", "video", ".mp4"),
        ),
        case_scopes=(
            CaseScopeRecord(
                scope_id="syn_scope_elig",
                campaign_id="campaign_syn",
                case_id="syn_case_01",
                scope_type="case",
                country="US",
                region="NA",
                audience="prospecting",
                platform="Meta",
                channel="social",
                device="mobile",
                os="iOS",
                language="en",
                age_band="25-34",
                eligible=1,
                max_spend_usd=200.0,
            ),
        ),
        ad_limits=(
            # < as_of, active
            AdLimitRecord(
                limit_id="syn_lim_lt",
                scope_id="syn_scope_elig",
                ad_id="syn_ad_01",
                max_spend_usd=100.0,
                remaining_capacity=None,
                effective_on="2026-05-09",
                reported_on="2026-05-09",
                reason="Active prior limit",
            ),
            # == as_of, future_effective on or before deadline (2026-05-12 <= 2026-05-15)
            AdLimitRecord(
                limit_id="syn_lim_eq_future_before_dl",
                scope_id="syn_scope_elig",
                ad_id="syn_ad_01",
                max_spend_usd=80.0,
                remaining_capacity=None,
                effective_on="2026-05-12",
                reported_on="2026-05-10",
                reason="Future limit before deadline",
            ),
            # == as_of, future_effective AFTER deadline (2026-05-20 > 2026-05-15)
            AdLimitRecord(
                limit_id="syn_lim_eq_future_after_dl",
                scope_id="syn_scope_elig",
                ad_id=None,
                max_spend_usd=150.0,
                remaining_capacity=None,
                effective_on="2026-05-20",
                reported_on="2026-05-10",
                reason="Future limit after deadline",
            ),
            # > as_of -> EXCLUDED
            AdLimitRecord(
                limit_id="syn_lim_gt_excluded",
                scope_id="syn_scope_elig",
                ad_id="syn_ad_02",
                max_spend_usd=50.0,
                remaining_capacity=None,
                effective_on="2026-05-11",
                reported_on="2026-05-11",
                reason="Post-as_of limit must be excluded",
            ),
        ),
        delivery_report=(
            # < as_of
            DeliveryRecord("syn_del_lt", "syn_scope_elig", "syn_ad_01", "2026-05-09", 1000, 50, 60, 400, 40.0),
            # == as_of
            DeliveryRecord("syn_del_eq", "syn_scope_elig", "syn_ad_02", "2026-05-10", 1200, 60, 70, 500, 50.0),
            # > as_of -> EXCLUDED
            DeliveryRecord("syn_del_gt_excluded", "syn_scope_elig", "syn_ad_01", "2026-05-11", 1500, 75, 80, 600, 60.0),
        ),
        outcome_reports=(
            # < as_of
            OutcomeReportRecord("syn_out_lt", "syn_del_lt", "purchase", "outcome", 10, "2026-05-09", None, "7d"),
            # == as_of
            OutcomeReportRecord("syn_out_eq", "syn_del_eq", "purchase", "outcome", 12, "2026-05-10", None, "7d"),
            # > as_of on visible delivery -> EXCLUDED
            OutcomeReportRecord("syn_out_gt_excluded", "syn_del_eq", "purchase", "outcome", 15, "2026-05-11", None, "7d"),
            # attached to post-as_of delivery -> EXCLUDED
            OutcomeReportRecord("syn_out_post_del_excluded", "syn_del_gt_excluded", "purchase", "outcome", 20, "2026-05-11", None, "7d"),
        ),
        secondary_reports=(
            # < as_of
            SecondaryReportRecord("syn_sec_lt", "syn_del_lt", "refund_rate", 1, 20, 7, "2026-05-09", None),
            # == as_of
            SecondaryReportRecord("syn_sec_eq", "syn_del_eq", "refund_rate", 1, 25, 7, "2026-05-10", None),
            # > as_of -> EXCLUDED
            SecondaryReportRecord("syn_sec_gt_excluded", "syn_del_eq", "refund_rate", 2, 25, 7, "2026-05-11", None),
        ),
        ab_tests=(
            # < as_of
            AbTestRecord("syn_ab_lt", "arm_a", "syn_del_lt", "random", "hook", "audience", "2026-05-09"),
            AbTestRecord("syn_ab_lt", "arm_b", "syn_del_eq", "random", "hook", "audience", "2026-05-09"),
            # == as_of
            AbTestRecord("syn_ab_eq", "arm_a", "syn_del_lt", "random", "cta", "audience", "2026-05-10"),
            AbTestRecord("syn_ab_eq", "arm_b", "syn_del_eq", "random", "cta", "audience", "2026-05-10"),
            # > as_of -> EXCLUDED
            AbTestRecord("syn_ab_gt_excluded", "arm_a", "syn_del_lt", "random", "offer", "audience", "2026-05-11"),
            AbTestRecord("syn_ab_gt_excluded", "arm_b", "syn_del_eq", "random", "offer", "audience", "2026-05-11"),
        ),
        video_segment_metrics=(
            # < as_of
            VideoSegmentMetricRecord("syn_vseg_lt", "syn_del_lt", 0, 3000, 400, 300, 10, "2026-05-09"),
            # == as_of
            VideoSegmentMetricRecord("syn_vseg_eq", "syn_del_eq", 0, 3000, 500, 350, 12, "2026-05-10"),
            # > as_of -> EXCLUDED
            VideoSegmentMetricRecord("syn_vseg_gt_excluded", "syn_del_eq", 3000, 6000, 350, 200, 5, "2026-05-11"),
        ),
    )
    WorkspaceManager(db_path).populate_campaign(bundle, loaded_at="2026-05-10T00:00:00Z")


def _populate_synthetic_gap_and_snapshot_workspace(db_path: Path) -> None:
    """Populate a synthetic workspace testing unavailable gaps and snapshot superseding."""
    initialize_empty_workspace(db_path)
    bundle = CampaignDataBundle(
        campaign_id="campaign_gap",
        request_dataset=SAMPLE_REQUESTS_FILENAME,
        brief=CampaignBrief(
            campaign_id="campaign_gap",
            brand_slug="gapbrand",
            title="Synthetic Gap Campaign",
            brief_path="campaign_briefs/gapbrand.md",
            brief_markdown="# Synthetic Gap Campaign\n",
            about_section="Synthetic gap about text.",
            success_criteria_section="Synthetic gap success criteria.",
            budget_section="- **Total budget** USD 500.\n",
        ),
        cases=(
            CaseRequest(
                case_id="gap_case_01",
                campaign_id="campaign_gap",
                question="Assess secondary evidence gaps and settled snapshots.",
                as_of="2026-05-10",
                decision_deadline="2026-05-12",
                budget_usd=100.0,
                objective="cost_per_outcome",
                success_event="purchase",
                outcome_value_usd=None,
                incentive_cost_usd=None,
                secondary_metric="refund_rate",
                secondary_operator="<=",
                secondary_limit_pct=5.0,
            ),
        ),
        supporting_data_sources=(
            SupportingDataSource(
                source_key="campaign_gap:request_csv:sample",
                campaign_id="campaign_gap",
                source_type="request_csv",
                source_name=SAMPLE_REQUESTS_FILENAME,
                relative_path=SAMPLE_REQUESTS_FILENAME,
                exists_on_disk=True,
                record_count=1,
                notes="synthetic",
            ),
        ),
        ads=(
            AdRecord("gap_ad_01", "campaign_gap", "Copy 1", "Buy", None, "campaign", "GapBrand"),
        ),
        ad_media_assets=(),
        case_scopes=(
            CaseScopeRecord(
                scope_id="gap_scope_01",
                campaign_id="campaign_gap",
                case_id="gap_case_01",
                scope_type="case",
                country="US",
                region="NA",
                audience="prospecting",
                platform="Meta",
                channel="social",
                device="mobile",
                os="iOS",
                language="en",
                age_band="25-34",
                eligible=1,
                max_spend_usd=100.0,
            ),
        ),
        ad_limits=(),
        delivery_report=(
            # Zero secondary report at all
            DeliveryRecord("gap_del_no_sec", "gap_scope_01", "gap_ad_01", "2026-05-06", 1000, 40, 50, None, 25.0),
            # Only post-as_of secondary report (invisible at as_of -> unavailable gap!)
            DeliveryRecord("gap_del_only_post_sec", "gap_scope_01", "gap_ad_01", "2026-05-07", 1000, 40, 50, None, 25.0),
            # Older pending snapshot superseded by newer settled snapshot <= as_of
            DeliveryRecord("gap_del_superseded", "gap_scope_01", "gap_ad_01", "2026-05-05", 1000, 40, 50, None, 25.0),
        ),
        outcome_reports=(
            OutcomeReportRecord("gap_out_1", "gap_del_no_sec", "purchase", "outcome", 10, "2026-05-08", None, "7d"),
            OutcomeReportRecord("gap_out_2", "gap_del_only_post_sec", "purchase", "outcome", 10, "2026-05-09", None, "7d"),
            OutcomeReportRecord("gap_out_3", "gap_del_superseded", "purchase", "outcome", 10, "2026-05-08", None, "7d"),
        ),
        secondary_reports=(
            # Post-as_of report on gap_del_only_post_sec
            SecondaryReportRecord("gap_sec_post_only", "gap_del_only_post_sec", "refund_rate", 1, 100, 7, "2026-05-11", None),
            # Older pending snapshot on gap_del_superseded (reported 2026-05-08, settles 2026-05-10)
            SecondaryReportRecord("gap_sec_old_pending", "gap_del_superseded", "refund_rate", None, 100, 7, "2026-05-08", "2026-05-10"),
            # Newer settled snapshot on gap_del_superseded (reported 2026-05-10, 2/100 = 2.0% <= 5.0%)
            SecondaryReportRecord("gap_sec_new_settled", "gap_del_superseded", "refund_rate", 2, 100, 7, "2026-05-10", None),
        ),
        ab_tests=(),
        video_segment_metrics=(),
    )
    WorkspaceManager(db_path).populate_campaign(bundle, loaded_at="2026-05-10T00:00:00Z")


class TestCriterion01SampleCampaignSelection(unittest.TestCase):
    """Criterion 1: First campaign selected deterministically from sample_marketing_requests.csv ONLY."""

    def test_first_sample_campaign_selected_deterministically(self) -> None:
        preparer = SampleCampaignPreparer(DATASET_DIR)
        campaign_ids = preparer.list_campaign_ids()

        self.assertEqual(len(campaign_ids), 30)
        self.assertEqual(campaign_ids[0], "campaign_01")
        self.assertEqual(preparer.select_first_campaign_id(), "campaign_01")

        bundle_a = preparer.prepare_first_campaign()
        bundle_b = preparer.prepare_first_campaign()
        self.assertEqual(bundle_a, bundle_b)
        self.assertEqual(bundle_a.campaign_id, "campaign_01")
        self.assertEqual(bundle_a.request_dataset, SAMPLE_REQUESTS_FILENAME)
        self.assertEqual(SAMPLE_REQUESTS_FILENAME, "sample_marketing_requests.csv")
        self.assertEqual(tuple(c.case_id for c in bundle_a.cases), ("case_02",))

    def test_stage1_source_code_never_references_scored_marketing_requests_csv(self) -> None:
        scored_csv_re = re.compile(r"(?<!sample_)marketing_requests\.csv")
        stage1_files = sorted(STAGE1_PKG_DIR.glob("*.py")) + [STAGE1_CLI_SCRIPT]
        self.assertGreaterEqual(len(stage1_files), 10)

        for py_file in stage1_files:
            source = py_file.read_text(encoding="utf-8")
            with self.subTest(file=py_file.relative_to(REPO_ROOT).as_posix()):
                self.assertIsNone(
                    scored_csv_re.search(source),
                    f"Non-sample 'marketing_requests.csv' reference found in {py_file.name}.",
                )
                tree = ast.parse(source, filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        self.assertIsNone(
                            scored_csv_re.search(node.value),
                            f"String literal referencing scored CSV found in {py_file.name}: {node.value!r}",
                        )

    def test_workspace_manager_rejects_non_sample_bundle(self) -> None:
        scored_bundle = DatasetReader(
            DATASET_DIR, requests_filename="marketing_requests.csv"
        ).prepare_campaign("campaign_01")
        self.assertEqual(scored_bundle.request_dataset, "marketing_requests.csv")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)

            with self.assertRaises(Stage1ContextError) as ctx:
                WorkspaceManager(tmp_db).populate_campaign(scored_bundle)
            self.assertIn("sample_marketing_requests.csv", str(ctx.exception))

            report = inspect_workspace_schema(tmp_db)
            self.assertTrue(report.is_empty)


class TestCriterion02And03WorkspacePopulationAndCases(unittest.TestCase):
    """Criteria 2 & 3: Atomic, FK-enforced workspace population and full sample-case availability."""

    def test_populate_campaign_01_atomic_fk_clean_preserves_ineligible_and_post_as_of(self) -> None:
        bundle_01 = SampleCampaignPreparer(DATASET_DIR).prepare_first_campaign()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)

            load_result = WorkspaceManager(tmp_db).populate_campaign(
                bundle_01, loaded_at="2026-12-12T00:00:00Z"
            )
            self.assertEqual(load_result.campaign_id, "campaign_01")
            self.assertEqual(load_result.request_dataset, SAMPLE_REQUESTS_FILENAME)
            self.assertFalse(load_result.already_populated)
            self.assertEqual(load_result.loaded_at, "2026-12-12T00:00:00Z")

            expected_counts = {
                "campaigns": 1,
                "supporting_data_sources": 14,
                "cases": 1,
                "ads": 9,
                "ad_media_assets": 9,
                "case_scopes": 4,
                "ad_limits": 0,
                "delivery_report": 20,
                "outcome_reports": 40,
                "secondary_reports": 22,
                "ab_tests": 0,
                "video_segment_metrics": 0,
            }
            self.assertEqual(load_result.row_counts, expected_counts)

            report = inspect_workspace_schema(tmp_db)
            self.assertTrue(report.foreign_keys_enabled)
            self.assertEqual(report.foreign_key_violations, ())
            self.assertEqual(report.row_counts, expected_counts)

            # Verify ineligible scopes (eligible=0) and raw post-as_of secondary rows are preserved
            with closing(connect_workspace(tmp_db, read_only=True)) as conn:
                self.assertEqual(conn.execute("PRAGMA foreign_keys;").fetchone()[0], 1)
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

                ineligible_ids = sorted(
                    row["scope_id"]
                    for row in conn.execute(
                        "SELECT scope_id FROM case_scopes WHERE eligible = 0"
                    ).fetchall()
                )
                self.assertEqual(ineligible_ids, ["scope_35", "scope_64"])

                post_as_of_sec = sorted(
                    row["report_id"]
                    for row in conn.execute(
                        "SELECT report_id FROM secondary_reports WHERE reported_on > '2026-01-17'"
                    ).fetchall()
                )
                self.assertEqual(post_as_of_sec, ["secondary-report_09", "secondary-report_20"])

    def test_repopulate_same_campaign_is_idempotent_without_duplicates(self) -> None:
        bundle_01 = SampleCampaignPreparer(DATASET_DIR).prepare_first_campaign()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)
            manager = WorkspaceManager(tmp_db)

            first = manager.populate_campaign(bundle_01, loaded_at="2026-12-12T00:00:00Z")
            second = manager.populate_campaign(bundle_01, loaded_at="2026-12-12T12:00:00Z")

            self.assertFalse(first.already_populated)
            self.assertTrue(second.already_populated)
            self.assertEqual(second.loaded_at, "2026-12-12T00:00:00Z")
            self.assertEqual(second.row_counts, first.row_counts)
            self.assertEqual(inspect_workspace_schema(tmp_db).row_counts, first.row_counts)

    def test_populate_second_different_campaign_raises_conflict_and_preserves_first(self) -> None:
        preparer = SampleCampaignPreparer(DATASET_DIR)
        bundle_01 = preparer.prepare_campaign("campaign_01")
        bundle_03 = preparer.prepare_campaign("campaign_03")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)
            manager = WorkspaceManager(tmp_db)

            first = manager.populate_campaign(bundle_01)
            with self.assertRaises(WorkspaceConflictError):
                manager.populate_campaign(bundle_03)

            report = inspect_workspace_schema(tmp_db)
            self.assertEqual(report.row_counts, first.row_counts)
            self.assertEqual(CaseSelector(tmp_db).get_active_campaign_id(), "campaign_01")

    def test_mid_transaction_sqlite_failure_rolls_back_atomically(self) -> None:
        bundle_01 = SampleCampaignPreparer(DATASET_DIR).prepare_first_campaign()
        # Inject a foreign-key-violating media asset mid-bundle (after campaigns, cases, ads)
        bad_media = AdMediaAsset(
            ad_id="nonexistent_ad_fk_violation",
            position=0,
            media_path="media/broken.jpg",
            media_type="image",
            file_ext=".jpg",
        )
        broken_bundle = replace(
            bundle_01,
            ad_media_assets=(*bundle_01.ad_media_assets, bad_media),
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)

            with self.assertRaises(WorkspaceSchemaError):
                WorkspaceManager(tmp_db).populate_campaign(broken_bundle)

            report = inspect_workspace_schema(tmp_db)
            self.assertTrue(report.is_empty)
            self.assertEqual(
                report.row_counts,
                {table: 0 for table in sorted(WORKSPACE_TABLE_ORDER)},
            )

    def test_multi_case_campaign_03_stores_all_sample_cases_and_peer_scopes(self) -> None:
        bundle_03 = SampleCampaignPreparer(DATASET_DIR).prepare_campaign("campaign_03")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)

            result = WorkspaceManager(tmp_db).populate_campaign(bundle_03)
            self.assertEqual(result.campaign_id, "campaign_03")
            self.assertEqual(result.row_counts["cases"], 3)
            self.assertEqual(result.row_counts["case_scopes"], 11)
            self.assertEqual(result.row_counts["ad_limits"], 1)
            self.assertEqual(result.row_counts["ab_tests"], 2)
            self.assertEqual(result.row_counts["video_segment_metrics"], 40)

            report = inspect_workspace_schema(tmp_db)
            self.assertEqual(report.foreign_key_violations, ())

            cases = CaseSelector(tmp_db).list_cases()
            self.assertEqual(
                tuple(c.case_id for c in cases),
                ("case_01", "case_04", "case_34"),
            )

            with closing(connect_workspace(tmp_db, read_only=True)) as conn:
                peer_scopes = sorted(
                    row["scope_id"]
                    for row in conn.execute(
                        "SELECT scope_id FROM case_scopes WHERE scope_type = 'peer' AND case_id IS NULL"
                    ).fetchall()
                )
                self.assertEqual(
                    peer_scopes,
                    ["scope_1265", "scope_1360", "scope_261", "scope_262"],
                )


class TestCriterion04CaseSelection(unittest.TestCase):
    """Criterion 4: Deterministic first-case selection and multi-case iteration."""

    def test_select_first_and_next_case_for_campaign_01_and_campaign_03(self) -> None:
        preparer = SampleCampaignPreparer(DATASET_DIR)

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Single-case campaign_01 -> case_02
            db_01 = Path(tmp_dir) / "ws_01.sqlite"
            initialize_empty_workspace(db_01)
            WorkspaceManager(db_01).populate_campaign(preparer.prepare_campaign("campaign_01"))

            sel_01 = CaseSelector(db_01)
            self.assertEqual(sel_01.get_active_campaign_id(), "campaign_01")
            first_01 = sel_01.select_first_case()
            self.assertEqual(first_01.case_id, "case_02")
            self.assertIsNone(sel_01.select_next_case("case_02"))
            with self.assertRaises(CaseNotFoundError):
                sel_01.select_case("case_999")

            # Multi-case campaign_03 -> case_01 -> case_04 -> case_34 -> None
            db_03 = Path(tmp_dir) / "ws_03.sqlite"
            initialize_empty_workspace(db_03)
            WorkspaceManager(db_03).populate_campaign(preparer.prepare_campaign("campaign_03"))

            sel_03 = CaseSelector(db_03)
            self.assertEqual(sel_03.select_first_case().case_id, "case_01")
            c1 = sel_03.select_next_case(None)
            assert c1 is not None
            self.assertEqual(c1.case_id, "case_01")
            c2 = sel_03.select_next_case("case_01")
            assert c2 is not None
            self.assertEqual(c2.case_id, "case_04")
            c3 = sel_03.select_next_case("case_04")
            assert c3 is not None
            self.assertEqual(c3.case_id, "case_34")
            self.assertIsNone(sel_03.select_next_case("case_34"))

    def test_empty_workspace_raises_workspace_not_populated_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            empty_db = Path(tmp_dir) / "empty.sqlite"
            initialize_empty_workspace(empty_db)
            selector = CaseSelector(empty_db)

            with self.assertRaises(WorkspaceNotPopulatedError):
                selector.get_active_campaign_id()
            with self.assertRaises(WorkspaceNotPopulatedError):
                selector.select_first_case()
            with self.assertRaises(WorkspaceNotPopulatedError):
                selector.select_next_case()


class TestCriterion05EvidenceRetrieval(unittest.TestCase):
    """Criterion 5: Scope-isolated, referenced-ad, multi-table evidence retrieval."""

    def test_retrieve_evidence_campaign_01_case_02_exact_counts(self) -> None:
        bundle_01 = SampleCampaignPreparer(DATASET_DIR).prepare_first_campaign()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)
            WorkspaceManager(tmp_db).populate_campaign(bundle_01)

            ev = EvidenceRetriever(tmp_db).retrieve_case_evidence("case_02")

            self.assertEqual(ev.case.case_id, "case_02")
            self.assertEqual(ev.campaign_id, "campaign_01")
            self.assertEqual(ev.brand_slug, "ikea")
            self.assertEqual(ev.brief_path, "campaign_briefs/ikea.md")

            self.assertEqual(tuple(s.scope_id for s in ev.eligible_scopes), ("scope_40", "scope_54"))
            self.assertEqual(tuple(s.scope_id for s in ev.ineligible_scopes), ("scope_35", "scope_64"))
            self.assertEqual(len(ev.unknown_eligibility_scopes), 0)
            self.assertEqual(len(ev.peer_scopes), 0)

            self.assertEqual(len(ev.direct_deliveries), 20)
            self.assertEqual(len(ev.peer_deliveries), 0)
            self.assertEqual(len(ev.direct_outcome_reports), 40)
            self.assertEqual(len(ev.direct_secondary_reports), 20)

            # Workspace DB stores all 9 campaign_01 ads/media; case_02 references 5 active ads/media
            self.assertEqual(inspect_workspace_schema(tmp_db).row_counts["ads"], 9)
            self.assertEqual(inspect_workspace_schema(tmp_db).row_counts["ad_media_assets"], 9)
            self.assertEqual(
                tuple(a.ad_id for a in ev.campaign_ads),
                ("ad_01", "ad_02", "ad_03", "ad_04", "ad_05"),
            )
            self.assertEqual(len(ev.ad_media_assets), 5)
            self.assertEqual(len(ev.peer_ads), 0)

    def test_retrieve_evidence_campaign_03_case_01_isolates_sibling_cases(self) -> None:
        bundle_03 = SampleCampaignPreparer(DATASET_DIR).prepare_campaign("campaign_03")
        sibling_scope_ids = {
            s.scope_id for s in bundle_03.case_scopes if s.case_id in ("case_04", "case_34")
        }
        sibling_delivery_ids = {
            d.delivery_id for d in bundle_03.delivery_report if d.scope_id in sibling_scope_ids
        }
        self.assertEqual(sibling_scope_ids, {"scope_04", "scope_32", "scope_69", "scope_103", "scope_125"})
        self.assertGreater(len(sibling_delivery_ids), 0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)
            WorkspaceManager(tmp_db).populate_campaign(bundle_03)

            ev = EvidenceRetriever(tmp_db).retrieve_case_evidence("case_01")

            self.assertEqual(tuple(s.scope_id for s in ev.eligible_scopes), ("scope_29", "scope_110"))
            self.assertEqual(len(ev.ineligible_scopes), 0)
            self.assertEqual(
                tuple(s.scope_id for s in ev.peer_scopes),
                ("scope_261", "scope_262", "scope_1265", "scope_1360"),
            )
            self.assertEqual(len(ev.direct_ad_limits), 1)
            self.assertEqual(ev.direct_ad_limits[0].record.limit_id, "ad-limit_01")
            self.assertEqual(ev.direct_ad_limits[0].applies_to, "ad_specific")
            self.assertEqual(ev.direct_ad_limits[0].temporal_status, "active")

            self.assertEqual(len(ev.direct_ab_tests), 1)
            self.assertEqual(ev.direct_ab_tests[0].comparison_id, "ab-test_01")
            self.assertTrue(ev.direct_ab_tests[0].is_multi_arm_complete)
            self.assertEqual(ev.direct_ab_tests[0].distinct_arm_count, 2)

            self.assertEqual(len(ev.direct_video_segments), 4)
            self.assertEqual(len(ev.direct_deliveries), 4)
            self.assertEqual(len(ev.peer_deliveries), 4)

            # Strict sibling-case isolation: zero case_04 or case_34 scopes/deliveries leak in
            retrieved_scope_ids = {
                *(s.scope_id for s in ev.eligible_scopes),
                *(s.scope_id for s in ev.ineligible_scopes),
                *(s.scope_id for s in ev.unknown_eligibility_scopes),
                *(s.scope_id for s in ev.peer_scopes),
            }
            retrieved_delivery_ids = {
                *(v.delivery.delivery_id for v in ev.direct_deliveries),
                *(v.delivery.delivery_id for v in ev.peer_deliveries),
            }
            self.assertTrue(retrieved_scope_ids.isdisjoint(sibling_scope_ids))
            self.assertTrue(retrieved_delivery_ids.isdisjoint(sibling_delivery_ids))
            self.assertTrue(ev.valid_source_ids.isdisjoint(sibling_scope_ids))
            self.assertTrue(ev.valid_source_ids.isdisjoint(sibling_delivery_ids))


class TestCriterion06AsOfFiltering(unittest.TestCase):
    """Criterion 6: Strict exclusion of post-as_of evidence across real and synthetic fixtures."""

    def test_real_campaign_01_case_02_excludes_post_as_of_and_prevents_prompt_leakage(self) -> None:
        bundle_01 = SampleCampaignPreparer(DATASET_DIR).prepare_first_campaign()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)
            WorkspaceManager(tmp_db).populate_campaign(bundle_01)

            ev = EvidenceRetriever(tmp_db).retrieve_case_evidence("case_02")
            brief_ctx = CampaignBriefProcessor(tmp_db).extract_for_evidence(ev)
            llm_req = Stage1PromptBuilder().build(ev, brief_ctx)

            self.assertEqual(ev.excluded_post_as_of_counts["secondary_reports"], 2)
            self.assertEqual(
                ev.excluded_post_as_of_source_ids,
                frozenset({"secondary-report_09", "secondary-report_20"}),
            )
            visible_sec_ids = {r.record.report_id for r in ev.direct_secondary_reports}
            self.assertNotIn("secondary-report_09", visible_sec_ids)
            self.assertNotIn("secondary-report_20", visible_sec_ids)
            self.assertTrue(ev.valid_source_ids.isdisjoint(ev.excluded_post_as_of_source_ids))

            # Zero post-as_of report IDs or post-as_of reported_on dates in prompt
            combined_prompt = llm_req.system_instruction + "\n" + llm_req.user_prompt
            for excluded_id in ev.excluded_post_as_of_source_ids:
                self.assertNotIn(excluded_id, combined_prompt)
            self.assertNotIn("reported_on=`2026-01-18`", llm_req.user_prompt)

    def test_synthetic_as_of_boundaries_across_all_six_dated_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "syn.sqlite"
            _populate_synthetic_boundary_workspace(tmp_db)

            ev = EvidenceRetriever(tmp_db).retrieve_case_evidence("syn_case_01")
            brief_ctx = CampaignBriefProcessor(tmp_db).extract_for_evidence(ev)
            llm_req = Stage1PromptBuilder().build(ev, brief_ctx)

            # 1. delivery_report: < and == included; > excluded
            self.assertEqual(
                tuple(v.delivery.delivery_id for v in ev.direct_deliveries),
                ("syn_del_eq", "syn_del_lt"),
            )
            self.assertEqual(ev.excluded_post_as_of_counts["delivery_report"], 1)

            # 2. ad_limits: < active, == future_effective (both deadline flavors), > excluded
            limits_by_id = {lim.record.limit_id: lim for lim in ev.direct_ad_limits}
            self.assertEqual(
                set(limits_by_id.keys()),
                {"syn_lim_lt", "syn_lim_eq_future_before_dl", "syn_lim_eq_future_after_dl"},
            )
            self.assertEqual(limits_by_id["syn_lim_lt"].temporal_status, "active")
            self.assertTrue(limits_by_id["syn_lim_lt"].is_active_at_as_of)

            fut_before = limits_by_id["syn_lim_eq_future_before_dl"]
            self.assertEqual(fut_before.temporal_status, "future_effective")
            self.assertFalse(fut_before.is_active_at_as_of)
            self.assertTrue(fut_before.effective_on_or_before_deadline)

            fut_after = limits_by_id["syn_lim_eq_future_after_dl"]
            self.assertEqual(fut_after.temporal_status, "future_effective")
            self.assertFalse(fut_after.is_active_at_as_of)
            self.assertFalse(fut_after.effective_on_or_before_deadline)
            self.assertEqual(ev.excluded_post_as_of_counts["ad_limits"], 1)

            # 3. outcome_reports: < and == included; > and post-delivery child excluded
            self.assertEqual(
                {r.record.report_id for r in ev.direct_outcome_reports},
                {"syn_out_lt", "syn_out_eq"},
            )
            self.assertEqual(ev.excluded_post_as_of_counts["outcome_reports"], 2)

            # 4. secondary_reports: < and == included; > excluded
            self.assertEqual(
                {r.record.report_id for r in ev.direct_secondary_reports},
                {"syn_sec_lt", "syn_sec_eq"},
            )
            self.assertEqual(ev.excluded_post_as_of_counts["secondary_reports"], 1)

            # 5. ab_tests: < and == included; > excluded
            self.assertEqual(
                {g.comparison_id for g in ev.direct_ab_tests},
                {"syn_ab_lt", "syn_ab_eq"},
            )
            self.assertEqual(ev.excluded_post_as_of_counts["ab_tests"], 2)

            # 6. video_segment_metrics: < and == included; > excluded
            self.assertEqual(
                {s.segment_report_id for s in ev.direct_video_segments},
                {"syn_vseg_lt", "syn_vseg_eq"},
            )
            self.assertEqual(ev.excluded_post_as_of_counts["video_segment_metrics"], 1)

            # All excluded IDs tracked and completely absent from prompt
            expected_excluded_ids = {
                "syn_lim_gt_excluded",
                "syn_del_gt_excluded",
                "syn_out_gt_excluded",
                "syn_out_post_del_excluded",
                "syn_sec_gt_excluded",
                "syn_ab_gt_excluded",
                "syn_vseg_gt_excluded",
            }
            self.assertEqual(ev.excluded_post_as_of_source_ids, frozenset(expected_excluded_ids))
            for excluded_id in expected_excluded_ids:
                self.assertNotIn(excluded_id, llm_req.user_prompt)
            self.assertNotIn("2026-05-11", llm_req.user_prompt)


class TestCriterion07PendingAndMissingSecondaryEvidence(unittest.TestCase):
    """Criterion 7: Pending secondary reports, unavailable gaps, and snapshot superseding."""

    def test_real_campaign_01_case_02_identifies_two_pending_secondary_reports(self) -> None:
        bundle_01 = SampleCampaignPreparer(DATASET_DIR).prepare_first_campaign()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)
            WorkspaceManager(tmp_db).populate_campaign(bundle_01)

            ev = EvidenceRetriever(tmp_db).retrieve_case_evidence("case_02")

            pending = [r for r in ev.direct_secondary_reports if r.status == "pending"]
            available = [r for r in ev.direct_secondary_reports if r.status == "available"]

            self.assertEqual(len(pending), 2)
            self.assertEqual(len(available), 18)
            self.assertEqual(ev.missing_evidence_gaps, ())

            pending_by_del = {r.record.delivery_id: r for r in pending}
            self.assertEqual(set(pending_by_del.keys()), {"delivery_07", "delivery_17"})

            for del_id, expected_rep_id in (
                ("delivery_07", "secondary-report_08"),
                ("delivery_17", "secondary-report_19"),
            ):
                rep = pending_by_del[del_id]
                self.assertEqual(rep.record.report_id, expected_rep_id)
                self.assertEqual(rep.record.reported_on, "2026-01-17")
                self.assertIsNone(rep.record.numerator)
                self.assertEqual(rep.record.settles_on, "2026-01-18")
                self.assertEqual(rep.status, "pending")
                self.assertIsNone(rep.rate_pct)
                self.assertIsNone(rep.meets_limit)
                self.assertTrue(rep.settles_on_or_before_deadline)
                self.assertTrue(rep.is_latest_snapshot)

            for rep in available:
                self.assertIsNotNone(rep.rate_pct)
                self.assertIsInstance(rep.meets_limit, bool)

    def test_synthetic_unavailable_gaps_and_newer_settled_snapshot_superseding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "gap.sqlite"
            _populate_synthetic_gap_and_snapshot_workspace(tmp_db)

            ev = EvidenceRetriever(tmp_db).retrieve_case_evidence("gap_case_01")

            # Both gap_del_no_sec and gap_del_only_post_sec produce unavailable secondary gaps
            sec_gaps = [g for g in ev.missing_evidence_gaps if g.evidence_kind == "secondary"]
            self.assertEqual(
                {g.delivery_id for g in sec_gaps},
                {"gap_del_no_sec", "gap_del_only_post_sec"},
            )
            for gap in sec_gaps:
                self.assertEqual(gap.status, "unavailable")
                self.assertEqual(gap.expected_metric, "refund_rate")

            # Newer settled snapshot supersedes older pending snapshot on gap_del_superseded
            by_rep = {r.record.report_id: r for r in ev.direct_secondary_reports}
            self.assertEqual(set(by_rep.keys()), {"gap_sec_old_pending", "gap_sec_new_settled"})

            old_snap = by_rep["gap_sec_old_pending"]
            new_snap = by_rep["gap_sec_new_settled"]
            self.assertEqual(old_snap.status, "pending")
            self.assertFalse(old_snap.is_latest_snapshot)
            self.assertEqual(new_snap.status, "available")
            self.assertTrue(new_snap.is_latest_snapshot)
            self.assertAlmostEqual(new_snap.rate_pct or 0.0, 2.0)
            self.assertTrue(new_snap.meets_limit)


class TestCriterion08BriefProcessing(unittest.TestCase):
    """Criterion 8: Relevant verbatim campaign brief extraction from SQLite."""

    def test_brief_processor_case_02_extracts_verbatim_and_omits_irrelevant_budget_items(self) -> None:
        bundle_01 = SampleCampaignPreparer(DATASET_DIR).prepare_first_campaign()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)
            WorkspaceManager(tmp_db).populate_campaign(bundle_01)

            ev = EvidenceRetriever(tmp_db).retrieve_case_evidence("case_02")
            brief_ctx = CampaignBriefProcessor(tmp_db).extract_for_evidence(ev)

            self.assertEqual(brief_ctx.campaign_id, "campaign_01")
            self.assertEqual(brief_ctx.brand_slug, "ikea")
            self.assertEqual(brief_ctx.brief_path, "campaign_briefs/ikea.md")

            headings = tuple(s.heading for s in brief_ctx.relevant_sections)
            self.assertEqual(headings, ("What the campaign is about", "Success criteria"))

            by_heading = {s.heading: s.content for s in brief_ctx.relevant_sections}
            self.assertEqual(by_heading["What the campaign is about"], bundle_01.brief.about_section.strip())
            self.assertEqual(by_heading["Success criteria"], bundle_01.brief.success_criteria_section.strip())

            omitted_joined = "\n".join(brief_ctx.omitted_items)
            self.assertIn("Total budget", omitted_joined)
            self.assertIn("Testing allowance", omitted_joined)
            self.assertIn("Decision deadline", omitted_joined)

    def test_brief_processor_case_01_retains_testing_allowance(self) -> None:
        bundle_03 = SampleCampaignPreparer(DATASET_DIR).prepare_campaign("campaign_03")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)
            WorkspaceManager(tmp_db).populate_campaign(bundle_03)

            ev = EvidenceRetriever(tmp_db).retrieve_case_evidence("case_01")
            brief_ctx = CampaignBriefProcessor(tmp_db).extract_for_evidence(ev)

            headings = tuple(s.heading for s in brief_ctx.relevant_sections)
            self.assertEqual(headings, ("What the campaign is about", "Success criteria", "Budget"))
            budget_excerpt = brief_ctx.relevant_sections[2]
            self.assertIn("Testing allowance", budget_excerpt.content)
            self.assertNotIn("Total budget", budget_excerpt.content)

            omitted_joined = "\n".join(brief_ctx.omitted_items)
            self.assertIn("Total budget", omitted_joined)
            self.assertNotIn("Testing allowance", omitted_joined)


class TestCriterion09PromptBuilderAndGeminiService(unittest.TestCase):
    """Criterion 9: Expected Stage 1 analysis prompt and GeminiLLMService invocation."""

    def test_prompt_builder_includes_all_9_sections_anti_allocation_brief_and_evidence(self) -> None:
        bundle_01 = SampleCampaignPreparer(DATASET_DIR).prepare_first_campaign()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            initialize_empty_workspace(tmp_db)
            WorkspaceManager(tmp_db).populate_campaign(bundle_01)

            ev = EvidenceRetriever(tmp_db).retrieve_case_evidence("case_02")
            brief_ctx = CampaignBriefProcessor(tmp_db).extract_for_evidence(ev)
            request = Stage1PromptBuilder().build(ev, brief_ctx)

            self.assertEqual(request.temperature, 0.0)
            for heading in REQUIRED_CONTEXT_SECTIONS:
                self.assertIn(f"## {heading}", request.system_instruction)
            self.assertIn("Do NOT make final budget allocation", request.system_instruction)
            self.assertIn("allocations_json", request.system_instruction)

            self.assertIn("`case_02`", request.user_prompt)
            self.assertIn("`campaign_01`", request.user_prompt)
            self.assertIn("`2026-01-17`", request.user_prompt)
            self.assertIn("`scope_40`", request.user_prompt)
            self.assertIn("`scope_35`", request.user_prompt)
            self.assertIn("`secondary-report_08`", request.user_prompt)
            self.assertIn("status=`pending`", request.user_prompt)
            self.assertIn(bundle_01.brief.about_section.strip(), request.user_prompt)
            self.assertNotIn("secondary-report_09", request.user_prompt)
            self.assertNotIn("secondary-report_20", request.user_prompt)

    def test_gemini_service_defaults_overrides_env_key_lookup_and_sdk_arguments(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            svc_default = GeminiLLMService()
            self.assertEqual(svc_default.model_name, DEFAULT_GEMINI_MODEL)
            self.assertEqual(svc_default.model_name, "gemini-3.8-flash")
            self.assertEqual(svc_default.provider_name, "gemini")
            self.assertIsInstance(svc_default, LLMProvider)

        with patch.dict(os.environ, {"GEMINI_MODEL": "gemini-2.5-pro"}, clear=True):
            self.assertEqual(GeminiLLMService().model_name, "gemini-2.5-pro")
            self.assertEqual(
                GeminiLLMService(model_name="gemini-2.5-flash").model_name,
                "gemini-2.5-flash",
            )

        # Verify injected SDK client receives exact contents, config, model, and extracts token usage
        fake_client = _FakeGeminiClient(
            [_make_fake_sdk_response("## Case Understanding\n\nGrounded text.", prompt_tokens=111, output_tokens=222, total_tokens=333, finish_reason="STOP")]
        )
        svc = GeminiLLMService(model_name="gemini-custom-test", client=fake_client)
        req = LLMRequest(
            system_instruction="SYSTEM RULES",
            user_prompt="USER PAYLOAD",
            temperature=0.0,
            max_output_tokens=2048,
        )
        resp = svc.generate(req)

        self.assertEqual(len(fake_client.models.calls), 1)
        call = fake_client.models.calls[0]
        self.assertEqual(call["model"], "gemini-custom-test")
        self.assertEqual(call["contents"], "USER PAYLOAD")
        cfg = call["config"]
        if isinstance(cfg, dict):
            self.assertEqual(cfg["system_instruction"], "SYSTEM RULES")
            self.assertEqual(cfg["temperature"], 0.0)
            self.assertEqual(cfg["max_output_tokens"], 2048)
        else:
            self.assertEqual(getattr(cfg, "system_instruction"), "SYSTEM RULES")
            self.assertEqual(getattr(cfg, "temperature"), 0.0)
            self.assertEqual(getattr(cfg, "max_output_tokens"), 2048)

        self.assertEqual(resp.text, "## Case Understanding\n\nGrounded text.")
        self.assertEqual(resp.model_name, "gemini-custom-test")
        self.assertEqual(resp.provider_name, "gemini")
        self.assertEqual(resp.input_tokens, 111)
        self.assertEqual(resp.output_tokens, 222)
        self.assertEqual(resp.total_tokens, 333)
        self.assertEqual(resp.finish_reason, "STOP")

        # Verify GEMINI_API_KEY and fallback GOOGLE_API_KEY lookup through public generate()
        for env_vars, expected_key in (
            ({"GEMINI_API_KEY": "primary-key-123", "GOOGLE_API_KEY": "fallback-key-999"}, "primary-key-123"),
            ({"GOOGLE_API_KEY": "fallback-key-999"}, "fallback-key-999"),
        ):
            captured: dict[str, object] = {}

            class _FakeTypes:
                @staticmethod
                def HttpOptions(timeout: int) -> dict[str, int]:
                    return {"timeout": timeout}

                @staticmethod
                def GenerateContentConfig(**kwargs: object) -> dict[str, object]:
                    return kwargs

            class _FakeGenAI:
                @staticmethod
                def Client(api_key: str, http_options: object) -> _FakeGeminiClient:
                    captured["api_key"] = api_key
                    captured["http_options"] = http_options
                    return _FakeGeminiClient([_make_fake_sdk_response("ok response")])

            with (
                self.subTest(env_vars=env_vars),
                patch.dict(os.environ, env_vars, clear=True),
                patch.object(
                    GeminiLLMService,
                    "_import_genai",
                    staticmethod(lambda: (_FakeGenAI, SimpleNamespace(), _FakeTypes)),
                ),
            ):
                out = GeminiLLMService(timeout_seconds=15.0).generate(req)
                self.assertEqual(out.text, "ok response")
                self.assertEqual(captured["api_key"], expected_key)
                self.assertEqual(captured["http_options"], {"timeout": 15000})


class TestCriterion10And11PromisingAdsAndAntiAllocationGuardrails(unittest.TestCase):
    """Criteria 10 & 11: Promising ads grounded with evidence IDs; no final budget allocation."""

    def _load_case02_evidence(self, tmp_dir: str) -> tuple[Path, CaseEvidenceBundle]:
        tmp_db = Path(tmp_dir) / "ws.sqlite"
        initialize_empty_workspace(tmp_db)
        WorkspaceManager(tmp_db).populate_campaign(
            SampleCampaignPreparer(DATASET_DIR).prepare_first_campaign()
        )
        return tmp_db, EvidenceRetriever(tmp_db).retrieve_case_evidence("case_02")

    def test_pipeline_mocked_llm_identifies_promising_ads_with_grounded_citations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            tmp_contexts = Path(tmp_dir) / "contexts"
            initialize_empty_workspace(tmp_db)

            mock_provider = _RecordingMockProvider(
                [
                    LLMResponse(
                        text=_valid_case02_markdown(),
                        model_name=DEFAULT_GEMINI_MODEL,
                        provider_name="gemini",
                        input_tokens=1500,
                        output_tokens=600,
                        total_tokens=2100,
                        finish_reason="STOP",
                    )
                ]
            )
            pipeline = Stage1ContextPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=tmp_db,
                contexts_dir=tmp_contexts,
                llm_provider=mock_provider,
            )
            result = pipeline.run(generated_at="2026-12-12T10:00:00Z")

            self.assertEqual(result.campaign_id, "campaign_01")
            self.assertEqual(result.case_id, "case_02")
            self.assertEqual(result.as_of, "2026-01-17")
            self.assertEqual(mock_provider.call_count, 1)

            evidence = EvidenceRetriever(tmp_db).retrieve_case_evidence("case_02")
            cited_set = set(result.context_write.cited_source_ids)
            self.assertTrue(cited_set.issubset(evidence.valid_source_ids))
            self.assertTrue({"ad_04", "ad_01", "scope_40", "scope_54", "delivery_07", "secondary-report_08"}.issubset(cited_set))

            content = result.context_write.output_path.read_text(encoding="utf-8")
            self.assertIn("## Promising Advertisements", content)
            self.assertIn("## Evidence References", content)
            validation = ContextValidator().validate(content, evidence)
            self.assertTrue(validation.is_valid)

    def test_validator_accepts_analytical_dollar_mentions_and_negated_disclaimers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            _, evidence = self._load_case02_evidence(tmp_dir)
            md = _valid_case02_markdown(
                extra_decision=(
                    "Historical spend was $75.00 against a $171.00 case budget and $77.00 scope cap. "
                    "This stage does not commit $77.00 to scope_40 and must not allocate $77 to ad_04."
                )
            )
            res = ContextValidator().validate(md, evidence)
            self.assertTrue(res.is_valid)
            self.assertEqual(res.sections_found, REQUIRED_CONTEXT_SECTIONS)

    def test_validator_rejects_allocations_leakage_and_structural_defects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            _, evidence = self._load_case02_evidence(tmp_dir)
            validator = ContextValidator()

            bad_cases: list[tuple[str, str, str]] = [
                (
                    "directive_allocate",
                    _valid_case02_markdown(extra_decision="Allocate $77 to ad_04 in scope_40."),
                    "Anti-allocation",
                ),
                (
                    "directive_commit",
                    _valid_case02_markdown(extra_decision="Commit $50.00 for scope_54 immediately."),
                    "Anti-allocation",
                ),
                (
                    "allocations_json_field",
                    _valid_case02_markdown(extra_decision="Draft output: allocations_json = []"),
                    "allocations_json",
                ),
                (
                    "allocation_usd_field",
                    _valid_case02_markdown(extra_decision="Set allocation_usd for candidate ads."),
                    "allocation_usd",
                ),
                (
                    "final_allocation_header",
                    _valid_case02_markdown(extra_decision="\nFinal Allocation: ad_04 gets top share."),
                    "Final Allocation:",
                ),
                (
                    "leave_unallocated",
                    _valid_case02_markdown(extra_decision="Leave $17 unallocated for reserve."),
                    "unallocated",
                ),
                (
                    "post_as_of_leakage",
                    _valid_case02_markdown(
                        extra_promising="Confirmed via secondary-report_09 after cutoff."
                    ),
                    "secondary-report_09",
                ),
                (
                    "missing_section",
                    _valid_case02_markdown(omit_section="Risks and Uncertainties"),
                    "Missing required H2 section",
                ),
                (
                    "out_of_order_sections",
                    _valid_case02_markdown(
                        swap_sections=("Evidence Findings", "Promising Advertisements")
                    ),
                    "out of order",
                ),
                (
                    "placeholder_body",
                    _valid_case02_markdown(override_bodies={"Risks and Uncertainties": "TBD"}),
                    "insufficient or placeholder",
                ),
                (
                    "zero_grounded_citations",
                    "\n\n".join(
                        f"## {h}\n\nGeneric analytical prose without referencing any real identifier at all."
                        for h in REQUIRED_CONTEXT_SECTIONS
                    ),
                    "does not cite any valid visible source ID",
                ),
            ]

            for label, bad_md, expected_substr in bad_cases:
                with self.subTest(case=label):
                    with self.assertRaises(ContextValidationError) as ctx:
                        validator.validate(bad_md, evidence)
                    self.assertIn(expected_substr, str(ctx.exception))


class TestCriterion12ContextFileCreationAndOverwriteProtection(unittest.TestCase):
    """Criterion 12: Clean Markdown context file creation, metadata, overwrite guard, atomic regenerate."""

    def test_context_file_metadata_sections_overwrite_guard_and_safe_regeneration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "ws.sqlite"
            tmp_contexts = Path(tmp_dir) / "contexts"
            initialize_empty_workspace(tmp_db)

            md_v1 = _valid_case02_markdown(extra_promising="Version 1 analytical note.")
            md_v2 = _valid_case02_markdown(extra_promising="Version 2 updated analytical note.")
            md_bad = _valid_case02_markdown(extra_decision="Allocate $77 to ad_04 right now.")

            provider = _RecordingMockProvider(
                [
                    LLMResponse(
                        text=md_v1,
                        model_name=DEFAULT_GEMINI_MODEL,
                        provider_name="gemini",
                        input_tokens=1000,
                        output_tokens=500,
                        total_tokens=1500,
                        finish_reason="STOP",
                    ),
                    LLMResponse(
                        text=md_v2,
                        model_name=DEFAULT_GEMINI_MODEL,
                        provider_name="gemini",
                        input_tokens=1100,
                        output_tokens=550,
                        total_tokens=1650,
                        finish_reason="STOP",
                    ),
                    LLMResponse(
                        text=md_bad,
                        model_name=DEFAULT_GEMINI_MODEL,
                        provider_name="gemini",
                        input_tokens=900,
                        output_tokens=300,
                        total_tokens=1200,
                        finish_reason="STOP",
                    ),
                ]
            )
            pipeline = Stage1ContextPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=tmp_db,
                contexts_dir=tmp_contexts,
                llm_provider=provider,
            )

            # 1. Initial write creates {tmp_contexts}/case_02.md with header, Metadata, and 9 sections
            res1 = pipeline.run(generated_at="2026-12-12T01:00:00Z")
            out_path = tmp_contexts / "case_02.md"
            self.assertEqual(res1.context_write.output_path, out_path)
            self.assertFalse(res1.context_write.overwrote_existing)
            self.assertTrue(out_path.is_file())
            text_v1 = out_path.read_text(encoding="utf-8")

            self.assertTrue(text_v1.startswith("# Case Context: case_02\n"))
            self.assertIn("## Metadata", text_v1)
            self.assertIn("- **Case ID:** `case_02`", text_v1)
            self.assertIn("- **Campaign ID:** `campaign_01`", text_v1)
            self.assertIn("- **Analysis Timestamp (UTC):** `2026-12-12T01:00:00Z`", text_v1)
            self.assertIn(f"- **LLM Model:** `{DEFAULT_GEMINI_MODEL}`", text_v1)
            self.assertIn("Version 1 analytical note.", text_v1)
            for heading in REQUIRED_CONTEXT_SECTIONS:
                self.assertIn(f"## {heading}", text_v1)
            self.assertEqual(provider.call_count, 1)

            # 2. Second run with regenerate=False raises ContextFileExistsError BEFORE calling LLM
            with self.assertRaises(ContextFileExistsError):
                pipeline.run(regenerate=False, generated_at="2026-12-12T02:00:00Z")
            self.assertEqual(provider.call_count, 1)
            self.assertEqual(out_path.read_text(encoding="utf-8"), text_v1)

            # 3. regenerate=True atomically replaces the file
            res2 = pipeline.run(regenerate=True, generated_at="2026-12-12T03:00:00Z")
            self.assertTrue(res2.context_write.overwrote_existing)
            self.assertEqual(provider.call_count, 2)
            text_v2 = out_path.read_text(encoding="utf-8")
            self.assertIn("Version 2 updated analytical note.", text_v2)
            self.assertIn("2026-12-12T03:00:00Z", text_v2)
            self.assertEqual(
                sorted(p.name for p in tmp_contexts.iterdir()),
                ["GOAL.md", "POLICIES.md", "case_02.md"],
            )

            # 4. Failed regenerate=True preserves the prior valid file byte-for-byte intact
            with self.assertRaises(ContextValidationError):
                pipeline.run(regenerate=True, generated_at="2026-12-12T04:00:00Z")
            self.assertEqual(provider.call_count, 3)
            self.assertEqual(out_path.read_text(encoding="utf-8"), text_v2)
            self.assertEqual(
                sorted(p.name for p in tmp_contexts.iterdir()),
                ["GOAL.md", "POLICIES.md", "case_02.md"],
            )

    def test_unsafe_case_id_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            writer = ContextWriter(Path(tmp_dir) / "contexts")
            for unsafe_id in ("../escape", "a/b", "", ".hidden", "case 01"):
                with self.subTest(case_id=unsafe_id):
                    with self.assertRaises(Stage1ContextError):
                        writer.target_path(unsafe_id)


class TestCriterion13APIFailuresCLISafetyAndSqliteAudit(unittest.TestCase):
    """Criterion 13: API failure handling, zero partial files, CLI safety, and SQLite AST audit."""

    def test_gemini_missing_api_key_raises_configuration_error(self) -> None:
        req = LLMRequest(system_instruction="sys", user_prompt="user")
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMConfigurationError) as ctx:
                GeminiLLMService().generate(req)
            self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_gemini_rate_limit_transient_recovery_and_exhaustion(self) -> None:
        req = LLMRequest(system_instruction="sys", user_prompt="user")

        # Transient 429 recovery on attempt 3
        sleeps_recover: list[float] = []
        client_recover = _FakeGeminiClient(
            [
                _FakeAPIException("429 RESOURCE_EXHAUSTED", code=429, status="RESOURCE_EXHAUSTED"),
                _FakeAPIException("Too many requests", status_code=429),
                _make_fake_sdk_response("Recovered after retry"),
            ]
        )
        svc_recover = GeminiLLMService(
            max_retries=3,
            initial_backoff_seconds=1.0,
            client=client_recover,
            sleep_fn=sleeps_recover.append,
        )
        resp = svc_recover.generate(req)
        self.assertEqual(resp.text, "Recovered after retry")
        self.assertEqual(len(client_recover.models.calls), 3)
        self.assertEqual(sleeps_recover, [1.0, 2.0])

        # Exhausted 429 retries -> LLMRateLimitError
        sleeps_exhaust: list[float] = []
        client_exhaust = _FakeGeminiClient(
            [
                _FakeAPIException("quota exhausted", code=429, status="RESOURCE_EXHAUSTED"),
                _FakeAPIException("quota exhausted", code=429, status="RESOURCE_EXHAUSTED"),
                _FakeAPIException("quota exhausted", code=429, status="RESOURCE_EXHAUSTED"),
            ]
        )
        svc_exhaust = GeminiLLMService(
            max_retries=2,
            initial_backoff_seconds=0.5,
            client=client_exhaust,
            sleep_fn=sleeps_exhaust.append,
        )
        with self.assertRaises(LLMRateLimitError):
            svc_exhaust.generate(req)
        self.assertEqual(len(client_exhaust.models.calls), 3)
        self.assertEqual(sleeps_exhaust, [0.5, 1.0])

    def test_gemini_timeout_api_error_and_empty_response_handling(self) -> None:
        req = LLMRequest(system_instruction="sys", user_prompt="user")

        # TimeoutError and DEADLINE_EXCEEDED -> LLMTimeoutError (no retries)
        for timeout_exc in (
            TimeoutError("read timed out"),
            _FakeAPIException("DEADLINE_EXCEEDED", code=504, status="DEADLINE_EXCEEDED"),
        ):
            client_to = _FakeGeminiClient([timeout_exc])
            with self.subTest(exc=type(timeout_exc).__name__):
                with self.assertRaises(LLMTimeoutError):
                    GeminiLLMService(max_retries=3, client=client_to, sleep_fn=lambda _: None).generate(req)
                self.assertEqual(len(client_to.models.calls), 1)

        # Generic API error preserves status_code and redacts API key
        secret_key = "SUPER_SECRET_GEMINI_KEY_98765"

        class _FakeTypes:
            @staticmethod
            def HttpOptions(timeout: int) -> dict[str, int]:
                return {"timeout": timeout}

            @staticmethod
            def GenerateContentConfig(**kwargs: object) -> dict[str, object]:
                return kwargs

        class _FakeGenAI:
            @staticmethod
            def Client(api_key: str, http_options: object) -> _FakeGeminiClient:
                return _FakeGeminiClient(
                    [_FakeAPIException(f"Backend error for key {api_key}", status_code=500)]
                )

        with patch.object(
            GeminiLLMService,
            "_import_genai",
            staticmethod(lambda: (_FakeGenAI, SimpleNamespace(), _FakeTypes)),
        ):
            with self.assertRaises(LLMAPIError) as api_ctx:
                GeminiLLMService(api_key=secret_key, max_retries=0).generate(req)
            self.assertEqual(api_ctx.exception.status_code, 500)
            self.assertNotIn(secret_key, str(api_ctx.exception))
            self.assertIn("[REDACTED]", str(api_ctx.exception))

        # Empty / whitespace / None text -> LLMResponseFormatError
        for bad_text in ("", "   \n\t  ", None):
            client_empty = _FakeGeminiClient([_make_fake_sdk_response(bad_text)])
            with self.subTest(bad_text=bad_text):
                with self.assertRaises(LLMResponseFormatError):
                    GeminiLLMService(client=client_empty).generate(req)

    def test_pipeline_leaves_zero_partial_files_on_any_failure(self) -> None:
        failure_scenarios: list[tuple[str, LLMResponse | Exception, type[Exception]]] = [
            ("config_error", LLMConfigurationError("missing key"), LLMConfigurationError),
            ("rate_limit", LLMRateLimitError("429 exhausted"), LLMRateLimitError),
            ("timeout", LLMTimeoutError("timed out"), LLMTimeoutError),
            ("api_error", LLMAPIError("500 error", status_code=500), LLMAPIError),
            ("format_error", LLMResponseFormatError("empty text"), LLMResponseFormatError),
            (
                "validation_error",
                LLMResponse(
                    text=_valid_case02_markdown(extra_decision="Allocate $77 to ad_04."),
                    model_name=DEFAULT_GEMINI_MODEL,
                    provider_name="gemini",
                ),
                ContextValidationError,
            ),
        ]

        for label, outcome, expected_exc in failure_scenarios:
            with self.subTest(scenario=label), tempfile.TemporaryDirectory() as tmp_dir:
                tmp_db = Path(tmp_dir) / "ws.sqlite"
                tmp_contexts = Path(tmp_dir) / "contexts"
                initialize_empty_workspace(tmp_db)

                pipeline = Stage1ContextPipeline(
                    dataset_dir=DATASET_DIR,
                    workspace_db_path=tmp_db,
                    contexts_dir=tmp_contexts,
                    llm_provider=_RecordingMockProvider([outcome]),
                )
                with self.assertRaises(expected_exc):
                    pipeline.run()

                self.assertTrue(tmp_contexts.is_dir())
                self.assertEqual(
                    sorted(p.name for p in tmp_contexts.iterdir()),
                    ["GOAL.md", "POLICIES.md"],
                    f"Expected only foundation files (zero case/partial files) after {label} failure.",
                )

    def test_cli_populate_sample_and_prepare_case_missing_key_on_temp_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "cli_stage1.sqlite"
            tmp_contexts = Path(tmp_dir) / "contexts"
            initialize_empty_workspace(tmp_db)

            # 1. populate-sample succeeds and is idempotent
            proc1 = subprocess.run(
                [
                    sys.executable,
                    str(STAGE1_CLI_SCRIPT),
                    "populate-sample",
                    "--dataset-dir",
                    str(DATASET_DIR),
                    "--workspace-db",
                    str(tmp_db),
                    "--contexts-dir",
                    str(tmp_contexts),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc1.returncode, 0, msg=proc1.stderr)
            payload1 = json.loads(proc1.stdout)
            self.assertEqual(payload1["campaign_id"], "campaign_01")
            self.assertEqual(payload1["request_dataset"], SAMPLE_REQUESTS_FILENAME)
            self.assertFalse(payload1["already_populated"])
            self.assertEqual(payload1["first_case_id"], "case_02")
            self.assertTrue(payload1["goal_created"])
            self.assertTrue(payload1["policies_created"])

            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(STAGE1_CLI_SCRIPT),
                    "populate-sample",
                    "--dataset-dir",
                    str(DATASET_DIR),
                    "--workspace-db",
                    str(tmp_db),
                    "--contexts-dir",
                    str(tmp_contexts),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, msg=proc2.stderr)
            payload2 = json.loads(proc2.stdout)
            self.assertTrue(payload2["already_populated"])
            self.assertFalse(payload2["goal_created"])
            self.assertFalse(payload2["policies_created"])

            # 2. prepare-case with unset GEMINI_API_KEY / GOOGLE_API_KEY exits 1 with zero case files
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "STAGE1_DOTENV_PATH")
            }
            clean_env["STAGE1_LOAD_DOTENV"] = "0"
            proc_prep = subprocess.run(
                [
                    sys.executable,
                    str(STAGE1_CLI_SCRIPT),
                    "prepare-case",
                    "--dataset-dir",
                    str(DATASET_DIR),
                    "--workspace-db",
                    str(tmp_db),
                    "--contexts-dir",
                    str(tmp_contexts),
                ],
                cwd=str(REPO_ROOT),
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_prep.returncode, 1)
            self.assertIn("LLMConfigurationError", proc_prep.stderr)
            self.assertEqual(
                sorted(p.name for p in tmp_contexts.iterdir()),
                ["GOAL.md", "POLICIES.md"],
            )

    def test_stage1_ast_audit_zero_direct_sqlite3_connect_calls(self) -> None:
        stage1_files = sorted(STAGE1_PKG_DIR.glob("*.py")) + [STAGE1_CLI_SCRIPT]
        for py_file in stage1_files:
            with self.subTest(file=py_file.relative_to(REPO_ROOT).as_posix()):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                sqlite_aliases: set[str] = set()
                direct_connect_aliases: set[str] = set()

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name == "sqlite3":
                                sqlite_aliases.add(alias.asname or alias.name)
                    elif isinstance(node, ast.ImportFrom):
                        if node.level == 0 and node.module == "sqlite3":
                            for alias in node.names:
                                if alias.name in ("connect", "Connection"):
                                    direct_connect_aliases.add(alias.asname or alias.name)

                for node in ast.walk(tree):
                    if not isinstance(node, ast.Call):
                        continue
                    func = node.func
                    if (
                        isinstance(func, ast.Attribute)
                        and isinstance(func.value, ast.Name)
                        and func.value.id in sqlite_aliases
                        and func.attr in ("connect", "Connection")
                    ):
                        self.fail(
                            f"Direct sqlite3.{func.attr}() call found in {py_file.name}:{node.lineno}; "
                            f"all SQLite connections must go through campaign_prep.connect_workspace."
                        )
                    if isinstance(func, ast.Name) and func.id in direct_connect_aliases:
                        self.fail(
                            f"Direct imported sqlite3 {func.id}() call found in {py_file.name}:{node.lineno}."
                        )


if __name__ == "__main__":
    unittest.main()
