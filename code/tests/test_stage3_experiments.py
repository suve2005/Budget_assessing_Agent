"""Comprehensive offline verification suite for Stage 3 Experiment Analysis.

Covers all 18 required Stage 3 test areas plus validator bypasses, security/context
integrity checks, atomic write preservation, progressive pipeline resume/regeneration,
and CLI smoke checks.

Constraints enforced:
- 100% offline: ZERO live Gemini API calls (injected fake clients / mock providers only).
- Uses dataset/sample_marketing_requests.csv ONLY (never marketing_requests.csv).
- Uses tempfile.TemporaryDirectory() for all mutable workspace/context/dotenv files.
- Never reads, prints, modifies, or deletes repository .env or live workspace/dataset files.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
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
STAGE3_CLI_SCRIPT = CODE_DIR / "run_stage3_experiments.py"
LIVE_WORKSPACE_DB = REPO_ROOT / "workspace" / "current_campaign.sqlite"
LIVE_CONTEXTS_DIR = REPO_ROOT / "workspace" / "contexts"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import (  # noqa: E402
    AbTestRecord,
    AdRecord,
    CaseRequest,
    CaseScopeRecord,
    DeliveryRecord,
    OutcomeReportRecord,
    SecondaryReportRecord,
    initialize_empty_workspace,
)
import run_stage3_experiments  # noqa: E402
from stage1_context import (  # noqa: E402
    REQUIRED_CONTEXT_SECTIONS,
    AgentFoundation,
    AgentInitializer,
    EvidenceRetriever,
    GeminiLLMService,
    LLMAPIError,
    LLMConfigurationError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMResponseFormatError,
    LLMSafetyBlockedError,
    LLMTimeoutError,
    LLMUnexpectedFinishError,
    Stage1ContextPipeline,
)
from stage1_context.models import (  # noqa: E402
    AbTestGroup,
    CaseEvidenceBundle,
    ClassifiedOutcomeReport,
    ClassifiedSecondaryReport,
    ScopedDeliveryView,
)
from stage2_ads import (  # noqa: E402
    REQUIRED_STAGE2_SUBSECTIONS,
    STAGE2_HEADING,
    GeminiStage2ToolLoopService,
    Stage1ContextMissingError,
    Stage2LLMRequest,
    Stage2LLMResponse,
    ToolExecutionResult,
)
from stage3_experiments import (  # noqa: E402
    REQUIRED_STAGE3_SUBSECTIONS,
    STAGE3_HEADING,
    GeminiStage3Service,
    ProgressiveContextPipelineV3,
    Stage2ContextInvalidError,
    Stage2ContextMissingError,
    Stage3ContextAppender,
    Stage3ContextValidator,
    Stage3ContextWriteError,
    Stage3EvidenceBundle,
    Stage3ExperimentRetriever,
    Stage3ExperimentsPipeline,
    Stage3LLMRequest,
    Stage3LLMResponse,
    Stage3PromptBuilder,
    Stage3ValidationError,
    sanitize_secret_text,
    split_stage1_stage2_stage3,
    split_stage3,
)

_MODULE_TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
_PATCHERS: list[Any] = []
_LIVE_SNAPSHOT_BEFORE: dict[str, str] = {}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    for cls in (GeminiLLMService, GeminiStage2ToolLoopService, GeminiStage3Service):
        patcher = patch.object(cls, "_DEFAULT_DOTENV_PATH", nonexistent_dotenv)
        patcher.start()
        _PATCHERS.append(patcher)


def tearDownModule() -> None:
    """Restore patched dotenv paths, clean up temp dir, and verify live workspace untouched."""
    global _MODULE_TMP_DIR
    while _PATCHERS:
        _PATCHERS.pop().stop()
    if _MODULE_TMP_DIR is not None:
        _MODULE_TMP_DIR.cleanup()
        _MODULE_TMP_DIR = None
    snapshot_after = _snapshot_live_files()
    if snapshot_after != _LIVE_SNAPSHOT_BEFORE:
        raise AssertionError(
            "Protected live workspace or dataset files changed during Stage 3 tests!"
        )


# ---------------------------------------------------------------------------
# Deterministic test fixtures & fake LLM providers
# ---------------------------------------------------------------------------


def _setup_sample_workspace(
    tmp_dir: Path,
    campaign_id: str,
) -> tuple[Path, Path]:
    """Initialize and populate a temp workspace DB + contexts dir for a sample campaign."""
    db_path = tmp_dir / f"{campaign_id}.sqlite"
    contexts_dir = tmp_dir / f"contexts_{campaign_id}"
    initialize_empty_workspace(db_path)
    pipe = Stage1ContextPipeline(
        dataset_dir=DATASET_DIR,
        workspace_db_path=db_path,
        contexts_dir=contexts_dir,
    )
    pipe.initialize_foundation()
    pipe.populate_only(campaign_id=campaign_id)
    return db_path, contexts_dir


def _pick_record_citation(evidence: CaseEvidenceBundle) -> str:
    """Return a deterministic non-case/non-campaign valid source ID from CaseEvidenceBundle."""
    for grp in evidence.direct_ab_tests:
        return grp.comparison_id
    for dv in evidence.direct_deliveries:
        return dv.delivery.delivery_id
    for ad in evidence.campaign_ads:
        return ad.ad_id
    for sc in evidence.eligible_scopes:
        return sc.scope_id
    for sid in sorted(evidence.valid_source_ids):
        if sid not in {evidence.case.case_id, evidence.campaign_id}:
            return sid
    return evidence.case.case_id


def _build_valid_stage1_markdown(evidence: CaseEvidenceBundle) -> str:
    """Build valid Stage 1 Markdown body with all 9 required H2 sections."""
    case = evidence.case
    rec_id = (
        evidence.direct_deliveries[0].delivery.delivery_id
        if evidence.direct_deliveries
        else _pick_record_citation(evidence)
    )
    blocks: list[str] = []
    for section in REQUIRED_CONTEXT_SECTIONS:
        if section == "Evidence References":
            body = (
                f"- Active case `{case.case_id}` in `{case.campaign_id}` grounded in "
                f"visible source record `{rec_id}` on or before cutoff `{case.as_of}`."
            )
        else:
            body = (
                f"Analytical summary for `{case.case_id}` (`{case.campaign_id}`) under "
                f"objective `{case.objective}` as of `{case.as_of}`, referencing `{rec_id}` "
                "strictly for descriptive context without budget allocation."
            )
        blocks.append(f"## {section}\n\n{body}")
    return "\n\n".join(blocks)


def _build_valid_stage2_markdown(evidence: CaseEvidenceBundle) -> str:
    """Build valid Stage 2 Markdown body with all 9 required H3 subsections."""
    case = evidence.case
    rec_id = _pick_record_citation(evidence)
    blocks: list[str] = []
    for sub in REQUIRED_STAGE2_SUBSECTIONS:
        body = (
            f"Stage 2 observational analysis for `{case.case_id}` (`{case.campaign_id}`) "
            f"as of `{case.as_of}` referencing `{rec_id}`. This section summarizes creative "
            "and historical delivery patterns descriptively without causal overclaiming."
        )
        blocks.append(f"### {sub}\n\n{body}")
    return "\n\n".join(blocks)


def _build_valid_stage3_markdown(
    stage3_evidence: Stage3EvidenceBundle,
    *,
    overrides: dict[str, str] | None = None,
    include_leading_h2: bool = False,
) -> str:
    """Build valid Stage 3 Markdown body with all 9 required H3 subsections in exact order."""
    case = stage3_evidence.case_evidence.case
    rec_id = _pick_record_citation(stage3_evidence.case_evidence)
    arm_note = ""
    if stage3_evidence.direct_experiments:
        grp = stage3_evidence.direct_experiments[0]
        arm_ids = ", ".join(f"`{a.arm_id}` (`{a.delivery_id}`)" for a in grp.arms)
        arm_note = f" Direct experiment `{grp.comparison_id}` includes arms {arm_ids}."
    else:
        arm_note = (
            f" Zero direct controlled experiments are visible for `{case.case_id}` "
            f"on or before `{case.as_of}`; active record `{rec_id}` lacks A/B test coverage."
        )

    defaults: dict[str, str] = {
        "Experiment Evidence Inventory": (
            f"Active case `{case.case_id}` in `{case.campaign_id}` evaluated as of "
            f"`{case.as_of}`.{arm_note} All records strictly precede the cutoff."
        ),
        "Test Validity and Design": (
            f"Design audit for `{case.case_id}` referencing `{rec_id}` reviews assignment "
            "method, changed element, held-fixed controls, arm completeness, and settlement "
            "status descriptively; no p-value or confidence interval is available."
        ),
        "Primary and Secondary Metric Results": (
            f"Descriptive primary (`{case.objective}`) and secondary (`{case.secondary_metric}`) "
            f"metrics for `{case.case_id}` referencing `{rec_id}` are reported strictly from "
            "settled records without inferential statistics."
        ),
        "Confounding and Attribution": (
            f"Attribution review for `{case.case_id}` referencing `{rec_id}` distinguishes "
            "observational associations from controlled randomized experiments and documents "
            "any cross-arm scope or timing differences."
        ),
        "Applicability to the Current Campaign": (
            f"Applicability assessment for `{case.case_id}` (`{case.campaign_id}`) maps "
            f"experiment evidence (`{rec_id}`) to objective `{case.objective}`, guardrail "
            f"`{case.secondary_metric}`, and deadline `{case.decision_deadline}`."
        ),
        "Findings Confirmed": (
            f"Distinguishing original source records (`{rec_id}`) from inherited Stage 2 "
            f"interpretations for `{case.case_id}`: confirmed findings are limited strictly "
            "to valid, complete, settled controlled experiments."
        ),
        "Findings Qualified or Challenged": (
            f"Inherited Stage 1 and Stage 2 observations for `{case.case_id}` (`{rec_id}`) "
            "are classified as Qualified, Challenged, or Not addressed by available experiments "
            "according to controlled evidence completeness."
        ),
        "Remaining Uncertainty and Evidence Gaps": (
            f"Unresolved uncertainty for `{case.case_id}` (`{rec_id}`) includes untested "
            "ads or scopes, descriptive-only sample volume without variance data, and "
            "inconclusive differences that do not prove zero effect."
        ),
        "Stage 3 Conclusion": (
            f"Stage 3 analytical synthesis for `{case.case_id}` (`{case.campaign_id}`) "
            f"grounded in `{rec_id}` provides experiment validity context for downstream "
            "decision stages without making budget allocations."
        ),
    }
    if overrides:
        defaults.update(overrides)

    parts: list[str] = []
    if include_leading_h2:
        parts.append(f"## {STAGE3_HEADING}")
    for sub in REQUIRED_STAGE3_SUBSECTIONS:
        parts.append(f"### {sub}\n\n{defaults[sub]}")
    return "\n\n".join(parts)


def _write_stage1_and_stage2_context_file(
    *,
    contexts_dir: Path,
    evidence: CaseEvidenceBundle,
    stage1_generated_at: str = "2026-06-05T10:00:00Z",
    stage2_generated_at: str = "2026-06-05T10:05:00Z",
    include_stage2: bool = True,
) -> Path:
    """Write a canonical Stage 1 (+ optional Stage 2) case context file to disk."""
    contexts_dir.mkdir(parents=True, exist_ok=True)
    case = evidence.case
    stage1_header = "\n".join(
        [
            f"# Case Context: `{case.case_id}`",
            "",
            "## Metadata",
            "",
            f"- **Campaign ID:** `{case.campaign_id}`",
            f"- **Case ID:** `{case.case_id}`",
            f"- **As-Of Cutoff:** `{case.as_of}`",
            f"- **Generated At (UTC):** `{stage1_generated_at}`",
            "- **LLM Provider:** `fake`",
            "- **LLM Model:** `fake-stage1`",
        ]
    )
    stage1_text = stage1_header + "\n\n" + _build_valid_stage1_markdown(evidence) + "\n"
    full_text = stage1_text
    if include_stage2:
        stage2_header = "\n".join(
            [
                f"## {STAGE2_HEADING}",
                "",
                "- **Stage:** Stage 2 — Advertisement and Performance Analysis (Non-Decision Analytical Context)",
                f"- **Analysis Timestamp (UTC):** `{stage2_generated_at}`",
                f"- **Case ID:** `{case.case_id}`",
                f"- **Campaign ID:** `{case.campaign_id}`",
                f"- **As-Of Cutoff:** `{case.as_of}`",
                "- **LLM Provider:** `fake`",
                "- **LLM Model:** `fake-stage2`",
            ]
        )
        stage2_text = (
            stage2_header + "\n\n" + _build_valid_stage2_markdown(evidence) + "\n"
        )
        full_text = stage1_text + "\n" + stage2_text

    path = contexts_dir / f"{case.case_id}.md"
    path.write_text(full_text, encoding="utf-8", newline="\n")
    return path


class _FakeStage1LLM:
    def __init__(self, evidence_factory: Callable[[], CaseEvidenceBundle]) -> None:
        self._evidence_factory = evidence_factory
        self.calls: int = 0
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return "fake-stage1"

    @property
    def model_name(self) -> str:
        return "fake-stage1-model"

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        self.requests.append(request)
        return LLMResponse(
            text=_build_valid_stage1_markdown(self._evidence_factory()),
            model_name=self.model_name,
            provider_name=self.provider_name,
            input_tokens=100,
            output_tokens=200,
            total_tokens=300,
            finish_reason="STOP",
        )


class _FakeStage2ToolProvider:
    def __init__(self, evidence_factory: Callable[[], CaseEvidenceBundle]) -> None:
        self._evidence_factory = evidence_factory
        self.calls: int = 0

    @property
    def provider_name(self) -> str:
        return "fake-stage2"

    @property
    def model_name(self) -> str:
        return "fake-stage2-model"

    def run_with_tools(
        self,
        request: Stage2LLMRequest,
        tool_executor: Callable[[str, Any], ToolExecutionResult],
    ) -> Stage2LLMResponse:
        self.calls += 1
        return Stage2LLMResponse(
            text=_build_valid_stage2_markdown(self._evidence_factory()),
            model_name=self.model_name,
            provider_name=self.provider_name,
            rounds_completed=1,
            tool_call_trace=(),
            input_tokens=120,
            output_tokens=240,
            thoughts_tokens=0,
            tool_use_prompt_tokens=0,
            total_tokens=360,
            finish_reason="STOP",
        )


class _FakeStage3LLM:
    def __init__(
        self,
        text_or_factory: str | Callable[[Stage3LLMRequest], str],
        *,
        finish_reason: str | None = "STOP",
        model_name: str = "fake-stage3-model",
    ) -> None:
        self._text_or_factory = text_or_factory
        self._finish_reason = finish_reason
        self._model_name = model_name
        self.calls: int = 0
        self.requests: list[Stage3LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return "fake-stage3"

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, request: Stage3LLMRequest) -> Stage3LLMResponse:
        self.calls += 1
        self.requests.append(request)
        text = (
            self._text_or_factory(request)
            if callable(self._text_or_factory)
            else self._text_or_factory
        )
        return Stage3LLMResponse(
            text=text,
            model_name=self._model_name,
            provider_name=self.provider_name,
            input_tokens=150,
            output_tokens=250,
            total_tokens=400,
            finish_reason=self._finish_reason,
            thoughts_tokens=10,
        )


def _make_synthetic_case_evidence(
    *,
    case_id: str = "case_90",
    campaign_id: str = "campaign_90",
    as_of: str = "2026-06-05",
    decision_deadline: str = "2026-06-15",
    objective: str = "cost_per_outcome",
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    secondary_metric: str = "uninstall_rate",
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 10.0,
    scopes: tuple[CaseScopeRecord, ...] = (),
    peer_scopes: tuple[CaseScopeRecord, ...] = (),
    ads: tuple[AdRecord, ...] = (),
    peer_ads: tuple[AdRecord, ...] = (),
    deliveries: tuple[ScopedDeliveryView, ...] = (),
    peer_deliveries: tuple[ScopedDeliveryView, ...] = (),
    outcomes: tuple[ClassifiedOutcomeReport, ...] = (),
    peer_outcomes: tuple[ClassifiedOutcomeReport, ...] = (),
    secondaries: tuple[ClassifiedSecondaryReport, ...] = (),
    peer_secondaries: tuple[ClassifiedSecondaryReport, ...] = (),
    direct_ab_tests: tuple[AbTestGroup, ...] = (),
    peer_ab_tests: tuple[AbTestGroup, ...] = (),
    excluded_post_as_of_source_ids: frozenset[str] = frozenset(),
) -> CaseEvidenceBundle:
    """Build a valid synthetic CaseEvidenceBundle using real dataclass signatures."""
    case = CaseRequest(
        case_id=case_id,
        campaign_id=campaign_id,
        question="Which creative variation performed better under controlled conditions?",
        as_of=as_of,
        decision_deadline=decision_deadline,
        budget_usd=500.0,
        objective=objective,
        success_event="confirmed_install",
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
    )
    valid_ids: set[str] = {case_id, campaign_id}
    for s in (*scopes, *peer_scopes):
        valid_ids.add(s.scope_id)
    for a in (*ads, *peer_ads):
        valid_ids.add(a.ad_id)
    for d in (*deliveries, *peer_deliveries):
        valid_ids.add(d.delivery.delivery_id)
    for o in (*outcomes, *peer_outcomes):
        valid_ids.add(o.record.report_id)
    for sr in (*secondaries, *peer_secondaries):
        valid_ids.add(sr.record.report_id)
    for g in (*direct_ab_tests, *peer_ab_tests):
        valid_ids.add(g.comparison_id)

    return CaseEvidenceBundle(
        case=case,
        campaign_id=campaign_id,
        brand_slug="synthetic_brand",
        campaign_title="Synthetic Test Campaign",
        brief_path="briefs/synthetic.md",
        eligible_scopes=tuple(s for s in scopes if s.eligible == 1),
        ineligible_scopes=tuple(s for s in scopes if s.eligible == 0),
        unknown_eligibility_scopes=tuple(s for s in scopes if s.eligible is None),
        peer_scopes=peer_scopes,
        direct_ad_limits=(),
        peer_ad_limits=(),
        direct_deliveries=deliveries,
        peer_deliveries=peer_deliveries,
        direct_outcome_reports=outcomes,
        peer_outcome_reports=peer_outcomes,
        direct_secondary_reports=secondaries,
        peer_secondary_reports=peer_secondaries,
        missing_evidence_gaps=(),
        direct_ab_tests=direct_ab_tests,
        peer_ab_tests=peer_ab_tests,
        direct_video_segments=(),
        peer_video_segments=(),
        campaign_ads=ads,
        peer_ads=peer_ads,
        ad_media_assets=(),
        valid_source_ids=frozenset(valid_ids),
        excluded_post_as_of_counts={},
        excluded_post_as_of_source_ids=excluded_post_as_of_source_ids,
    )


def _make_scope(
    scope_id: str,
    *,
    campaign_id: str = "campaign_90",
    case_id: str = "case_90",
    scope_type: str = "direct",
    country: str = "US",
    region: str = "Boston",
    audience: str = "new_users",
    platform: str = "Facebook",
    channel: str = "feed",
    eligible: int | None = 1,
) -> CaseScopeRecord:
    return CaseScopeRecord(
        scope_id=scope_id,
        campaign_id=campaign_id,
        case_id=case_id,
        scope_type=scope_type,
        country=country,
        region=region,
        audience=audience,
        platform=platform,
        channel=channel,
        device="mobile",
        os="iOS",
        language="en",
        age_band="25-34",
        eligible=eligible,
        max_spend_usd=300.0,
    )


def _make_ad(
    ad_id: str,
    *,
    campaign_id: str = "campaign_90",
    ad_source: str = "campaign",
    brand: str = "SyntheticBrand",
) -> AdRecord:
    return AdRecord(
        ad_id=ad_id,
        campaign_id=campaign_id,
        ad_copy="Test copy",
        cta="Install Now",
        media_path=None,
        ad_source=ad_source,
        brand=brand,
    )


def _make_delivery(
    delivery_id: str,
    scope_id: str,
    ad_id: str,
    *,
    delivery_date: str = "2026-05-26",
    impressions: int = 1000,
    clicks: int = 50,
    spend_usd: float = 100.0,
    scope_type: str = "direct",
    scope_eligible: int | None = 1,
) -> ScopedDeliveryView:
    return ScopedDeliveryView(
        delivery=DeliveryRecord(
            delivery_id=delivery_id,
            scope_id=scope_id,
            ad_id=ad_id,
            delivery_date=delivery_date,
            impressions=impressions,
            clicks=clicks,
            interactions=10,
            video_starts=0,
            spend_usd=spend_usd,
        ),
        scope_type=scope_type,
        scope_eligible=scope_eligible,
    )


def _make_outcome(
    report_id: str,
    delivery_id: str,
    *,
    count: int | None = 10,
    reported_on: str = "2026-05-29",
    settles_on: str | None = "2026-05-30",
    status: str = "available",
    matches_success_event: bool = True,
) -> ClassifiedOutcomeReport:
    return ClassifiedOutcomeReport(
        record=OutcomeReportRecord(
            report_id=report_id,
            delivery_id=delivery_id,
            event="confirmed_install",
            stage="final",
            count=count,
            reported_on=reported_on,
            settles_on=settles_on,
            measurement_definition="7-day click",
        ),
        status=status,
        matches_success_event=matches_success_event,
        is_latest_snapshot=True,
        settles_on_or_before_deadline=True,
    )


def _make_secondary(
    report_id: str,
    delivery_id: str,
    *,
    numerator: int | None = 5,
    denominator: int | None = 100,
    rate_pct: float | None = 5.0,
    meets_limit: bool | None = True,
    reported_on: str = "2026-05-29",
    settles_on: str | None = "2026-05-30",
    status: str = "available",
    metric: str = "uninstall_rate",
) -> ClassifiedSecondaryReport:
    return ClassifiedSecondaryReport(
        record=SecondaryReportRecord(
            report_id=report_id,
            delivery_id=delivery_id,
            metric=metric,
            numerator=numerator,
            denominator=denominator,
            window_days=7,
            reported_on=reported_on,
            settles_on=settles_on,
        ),
        status=status,
        matches_case_metric=True,
        is_latest_snapshot=True,
        rate_pct=rate_pct,
        meets_limit=meets_limit,
        settles_on_or_before_deadline=True,
    )


def _make_ab_group(
    comparison_id: str,
    arms: tuple[tuple[str, str], ...],
    *,
    assignment_method: str | None = "randomized 50/50 split",
    changed_element: str | None = "headline copy",
    held_fixed: str | None = "audience, placement, budget, dates",
    reported_on: str = "2026-05-30",
) -> AbTestGroup:
    records = tuple(
        AbTestRecord(
            comparison_id=comparison_id,
            arm_id=arm_id,
            delivery_id=delivery_id,
            assignment_method=assignment_method,
            changed_element=changed_element,
            held_fixed=held_fixed,
            reported_on=reported_on,
        )
        for arm_id, delivery_id in arms
    )
    distinct_arms = len({arm_id for arm_id, _ in arms})
    return AbTestGroup(
        comparison_id=comparison_id,
        reported_on=reported_on,
        assignment_method=assignment_method,
        changed_element=changed_element,
        held_fixed=held_fixed,
        arms=records,
        distinct_arm_count=distinct_arms,
        is_multi_arm_complete=distinct_arms >= 2,
    )


def _build_two_arm_bundle(
    *,
    objective: str = "cost_per_outcome",
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    assignment_method: str | None = "randomized 50/50 split",
    changed_element: str | None = "headline copy",
    held_fixed: str | None = "audience, placement, budget, dates",
    arm2_scope_id: str = "scope_90",
    arm2_delivery_date: str = "2026-05-26",
    arm1_spend: float = 100.0,
    arm2_spend: float = 120.0,
    arm1_impressions: int = 2000,
    arm2_impressions: int = 2500,
    arm1_clicks: int = 100,
    arm2_clicks: int = 150,
    arm1_count: int | None = 10,
    arm2_count: int | None = 20,
    arm1_outcome_status: str = "available",
    arm2_outcome_status: str = "available",
    arm1_outcome_settles_on: str | None = "2026-05-30",
    arm2_outcome_settles_on: str | None = "2026-05-30",
    include_arm2_outcome: bool = True,
    arm1_sec_rate: float | None = 5.0,
    arm2_sec_rate: float | None = 8.0,
    arm2_sec_meets: bool | None = True,
    arm2_sec_status: str = "available",
    arm2_sec_settles_on: str | None = "2026-05-30",
    single_arm_only: bool = False,
    include_peer_test: bool = False,
    excluded_post_as_of_source_ids: frozenset[str] = frozenset(),
) -> Stage3EvidenceBundle:
    scopes: list[CaseScopeRecord] = [_make_scope("scope_90")]
    if arm2_scope_id != "scope_90":
        scopes.append(_make_scope(arm2_scope_id, region="Chicago", audience="returning_users"))

    ads = (_make_ad("ad_90"), _make_ad("ad_91"))
    d1 = _make_delivery(
        "delivery_90",
        "scope_90",
        "ad_90",
        delivery_date="2026-05-26",
        impressions=arm1_impressions,
        clicks=arm1_clicks,
        spend_usd=arm1_spend,
    )
    deliveries: list[ScopedDeliveryView] = [d1]
    outcomes: list[ClassifiedOutcomeReport] = [
        _make_outcome(
            "outcome-report_90",
            "delivery_90",
            count=arm1_count,
            status=arm1_outcome_status,
            settles_on=arm1_outcome_settles_on,
        )
    ]
    secondaries: list[ClassifiedSecondaryReport] = [
        _make_secondary(
            "secondary-report_90",
            "delivery_90",
            rate_pct=arm1_sec_rate,
            meets_limit=True,
        )
    ]

    if not single_arm_only:
        d2 = _make_delivery(
            "delivery_91",
            arm2_scope_id,
            "ad_91",
            delivery_date=arm2_delivery_date,
            impressions=arm2_impressions,
            clicks=arm2_clicks,
            spend_usd=arm2_spend,
        )
        deliveries.append(d2)
        if include_arm2_outcome:
            outcomes.append(
                _make_outcome(
                    "outcome-report_91",
                    "delivery_91",
                    count=arm2_count,
                    status=arm2_outcome_status,
                    settles_on=arm2_outcome_settles_on,
                )
            )
        secondaries.append(
            _make_secondary(
                "secondary-report_91",
                "delivery_91",
                rate_pct=arm2_sec_rate,
                meets_limit=arm2_sec_meets,
                status=arm2_sec_status,
                settles_on=arm2_sec_settles_on,
            )
        )
        arms_spec: tuple[tuple[str, str], ...] = (
            ("arm_01", "delivery_90"),
            ("arm_02", "delivery_91"),
        )
    else:
        arms_spec = (("arm_01", "delivery_90"),)

    direct_grp = _make_ab_group(
        "ab-test_90",
        arms_spec,
        assignment_method=assignment_method,
        changed_element=changed_element,
        held_fixed=held_fixed,
    )

    peer_scopes: tuple[CaseScopeRecord, ...] = ()
    peer_ads: tuple[AdRecord, ...] = ()
    peer_deliveries: tuple[ScopedDeliveryView, ...] = ()
    peer_outcomes: tuple[ClassifiedOutcomeReport, ...] = ()
    peer_ab_tests: tuple[AbTestGroup, ...] = ()
    if include_peer_test:
        peer_scopes = (_make_scope("scope_99", scope_type="peer", eligible=0),)
        peer_ads = (
            _make_ad("ad_98", ad_source="peer", brand="PeerBrand"),
            _make_ad("ad_99", ad_source="peer", brand="PeerBrand"),
        )
        peer_deliveries = (
            _make_delivery(
                "delivery_98", "scope_99", "ad_98", scope_type="peer", scope_eligible=0
            ),
            _make_delivery(
                "delivery_99", "scope_99", "ad_99", scope_type="peer", scope_eligible=0
            ),
        )
        peer_outcomes = (
            _make_outcome("outcome-report_98", "delivery_98", count=15),
            _make_outcome("outcome-report_99", "delivery_99", count=25),
        )
        peer_ab_tests = (
            _make_ab_group(
                "ab-test_99",
                (("arm_98", "delivery_98"), ("arm_99", "delivery_99")),
            ),
        )

    case_ev = _make_synthetic_case_evidence(
        objective=objective,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        scopes=tuple(scopes),
        peer_scopes=peer_scopes,
        ads=ads,
        peer_ads=peer_ads,
        deliveries=tuple(deliveries),
        peer_deliveries=peer_deliveries,
        outcomes=tuple(outcomes),
        peer_outcomes=peer_outcomes,
        secondaries=tuple(secondaries),
        direct_ab_tests=(direct_grp,),
        peer_ab_tests=peer_ab_tests,
        excluded_post_as_of_source_ids=excluded_post_as_of_source_ids,
    )
    return Stage3ExperimentRetriever(Path("unused.sqlite")).build_stage3_evidence(case_ev)


# ---------------------------------------------------------------------------
# Area 1 & 2: Active-Case Isolation & as_of Filtering
# ---------------------------------------------------------------------------


class TestStage3IsolationAndAsOfFiltering(unittest.TestCase):
    """Areas 1 & 2: Active-case isolation, peer quarantine, and strict as_of filtering."""

    def test_real_sample_campaign_with_ab_test_and_zero_experiment_campaign(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Campaign 03 / case_01 has real direct A/B test ab-test_01
            db3, _ = _setup_sample_workspace(tmp, "campaign_03")
            bundle_c1 = Stage3ExperimentRetriever(db3).retrieve_for_case("case_01")
            self.assertEqual(bundle_c1.case_id, "case_01")
            self.assertEqual(bundle_c1.campaign_id, "campaign_03")
            self.assertEqual(len(bundle_c1.direct_experiments), 1)
            grp = bundle_c1.direct_experiments[0]
            self.assertEqual(grp.comparison_id, "ab-test_01")
            self.assertFalse(grp.is_peer)
            self.assertEqual(grp.experiment_status, "completed_confirmed")
            self.assertTrue(bundle_c1.has_valid_complete_controlled_experiment)
            self.assertIn("ab-test_01", bundle_c1.allowed_source_ids)
            self.assertIn("arm_01", bundle_c1.allowed_source_ids)
            self.assertIn("arm_02", bundle_c1.allowed_source_ids)
            # Other cases in campaign_03 must NEVER leak into allowed_source_ids
            self.assertNotIn("case_04", bundle_c1.allowed_source_ids)
            self.assertNotIn("case_34", bundle_c1.allowed_source_ids)
            self.assertNotIn("case_02", bundle_c1.allowed_source_ids)

            # Campaign 01 / case_02 has 0 experiments
            db1, _ = _setup_sample_workspace(tmp, "campaign_01")
            bundle_c2 = Stage3ExperimentRetriever(db1).retrieve_for_case("case_02")
            self.assertEqual(bundle_c2.case_id, "case_02")
            self.assertEqual(len(bundle_c2.direct_experiments), 0)
            self.assertEqual(len(bundle_c2.peer_experiments), 0)
            self.assertFalse(bundle_c2.has_valid_complete_controlled_experiment)
            self.assertNotIn("ab-test_01", bundle_c2.allowed_source_ids)
            self.assertNotIn("case_01", bundle_c2.allowed_source_ids)

    def test_peer_experiments_are_quarantined_and_do_not_grant_valid_direct_flag(self) -> None:
        # Build case with ONLY a peer experiment (no direct experiments)
        peer_scopes = (_make_scope("scope_99", scope_type="peer", eligible=0),)
        peer_ads = (
            _make_ad("ad_98", ad_source="peer", brand="PeerBrand"),
            _make_ad("ad_99", ad_source="peer", brand="PeerBrand"),
        )
        peer_deliveries = (
            _make_delivery(
                "delivery_98", "scope_99", "ad_98", scope_type="peer", scope_eligible=0
            ),
            _make_delivery(
                "delivery_99", "scope_99", "ad_99", scope_type="peer", scope_eligible=0
            ),
        )
        peer_outcomes = (
            _make_outcome("outcome-report_98", "delivery_98", count=10),
            _make_outcome("outcome-report_99", "delivery_99", count=20),
        )
        peer_ab = (
            _make_ab_group(
                "ab-test_99",
                (("arm_98", "delivery_98"), ("arm_99", "delivery_99")),
            ),
        )
        case_ev = _make_synthetic_case_evidence(
            scopes=(_make_scope("scope_90"),),
            peer_scopes=peer_scopes,
            ads=(_make_ad("ad_90"),),
            peer_ads=peer_ads,
            deliveries=(_make_delivery("delivery_90", "scope_90", "ad_90"),),
            peer_deliveries=peer_deliveries,
            outcomes=(_make_outcome("outcome-report_90", "delivery_90"),),
            peer_outcomes=peer_outcomes,
            direct_ab_tests=(),
            peer_ab_tests=peer_ab,
        )
        bundle = Stage3ExperimentRetriever(Path("unused.sqlite")).build_stage3_evidence(case_ev)
        self.assertEqual(len(bundle.direct_experiments), 0)
        self.assertEqual(len(bundle.peer_experiments), 1)
        peer_grp = bundle.peer_experiments[0]
        self.assertTrue(peer_grp.is_peer)
        self.assertEqual(peer_grp.experiment_status, "peer_quarantined")
        self.assertFalse(bundle.has_valid_complete_controlled_experiment)

    def test_post_as_of_experiments_excluded_from_retrieval_and_prompt_tables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db3, ctx3 = _setup_sample_workspace(tmp, "campaign_03")
            # Insert a synthetic post-as_of A/B test row for case_01 (as_of=2026-06-05)
            con = sqlite3.connect(db3)
            try:
                con.execute(
                    """
                    INSERT INTO ab_tests
                    (comparison_id, arm_id, delivery_id, assignment_method, changed_element, held_fixed, reported_on)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "ab-test_999",
                        "arm_999",
                        "delivery_01",
                        "randomized",
                        "headline",
                        "audience",
                        "2026-06-06",
                    ),
                )
                con.commit()
            finally:
                con.close()

            bundle = Stage3ExperimentRetriever(db3).retrieve_for_case("case_01")
            direct_ids = {g.comparison_id for g in bundle.direct_experiments}
            self.assertNotIn("ab-test_999", direct_ids)
            self.assertNotIn("ab-test_999", bundle.allowed_source_ids)
            self.assertIn("ab-test_999", bundle.case_evidence.excluded_post_as_of_source_ids)
            self.assertIn(
                "secondary-report_05", bundle.case_evidence.excluded_post_as_of_source_ids
            )

            foundation = AgentInitializer(ctx3).validate_and_load()
            req = Stage3PromptBuilder().build(
                foundation=foundation,
                accumulated_context_markdown="# Case Context",
                stage3_evidence=bundle,
            )
            self.assertNotIn("ab-test_999", req.user_prompt)
            self.assertNotIn("secondary-report_05", req.user_prompt)

    def test_validator_rejects_post_as_of_citations_in_all_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db1, _ = _setup_sample_workspace(tmp, "campaign_01")
            bundle = Stage3ExperimentRetriever(db1).retrieve_for_case("case_02")
            self.assertIn(
                "secondary-report_09", bundle.case_evidence.excluded_post_as_of_source_ids
            )
            validator = Stage3ContextValidator()

            leaked_variants = [
                "Mentioning exact excluded ID secondary-report_09 in analysis.",
                "Mentioning uppercase excluded ID SECONDARY-REPORT_09 in analysis.",
                "Mentioning slash boundary ref/secondary-report_09 in analysis.",
                "Mentioning underscore variant secondary_report_09 in analysis.",
            ]
            for snippet in leaked_variants:
                with self.subTest(snippet=snippet):
                    md = _build_valid_stage3_markdown(
                        bundle,
                        overrides={
                            "Primary and Secondary Metric Results": (
                                f"Analysis for `case_02` (`delivery_06`): {snippet}"
                            )
                        },
                    )
                    with self.assertRaises(Stage3ValidationError) as ctx:
                        validator.validate(md, bundle)
                    joined = " ".join(ctx.exception.reasons).lower()
                    self.assertIn("post-as_of", joined)


# ---------------------------------------------------------------------------
# Area 3: Experiment Status & Settlement Handling
# ---------------------------------------------------------------------------


class TestStage3StatusAndSettlement(unittest.TestCase):
    """Area 3: Completed, pending settlement, single-arm, and missing-outcome statuses."""

    def test_completed_confirmed_experiment(self) -> None:
        bundle = _build_two_arm_bundle()
        grp = bundle.direct_experiments[0]
        self.assertEqual(grp.experiment_status, "completed_confirmed")
        self.assertTrue(grp.is_valid_controlled)
        self.assertTrue(grp.has_all_primary_settled)
        self.assertTrue(grp.has_all_secondary_settled)
        self.assertTrue(bundle.has_valid_complete_controlled_experiment)

    def test_pending_outcome_status_or_future_settles_on(self) -> None:
        # Case A: status="pending"
        b_pending = _build_two_arm_bundle(arm2_outcome_status="pending", arm2_count=None)
        self.assertEqual(b_pending.direct_experiments[0].experiment_status, "pending_settlement")
        self.assertFalse(b_pending.has_valid_complete_controlled_experiment)
        self.assertEqual(
            b_pending.direct_experiments[0].comparisons[0].comparison_status, "unsettled"
        )

        # Case B: settles_on > as_of (2026-06-10 > 2026-06-05)
        b_future = _build_two_arm_bundle(arm2_outcome_settles_on="2026-06-10")
        self.assertEqual(b_future.direct_experiments[0].experiment_status, "pending_settlement")
        self.assertFalse(b_future.has_valid_complete_controlled_experiment)

    def test_pending_secondary_status_or_future_settles_on(self) -> None:
        b_sec_pending = _build_two_arm_bundle(arm2_sec_status="pending", arm2_sec_rate=None)
        self.assertEqual(
            b_sec_pending.direct_experiments[0].experiment_status, "pending_settlement"
        )
        self.assertFalse(b_sec_pending.has_valid_complete_controlled_experiment)

        b_sec_future = _build_two_arm_bundle(arm2_sec_settles_on="2026-06-12")
        self.assertEqual(
            b_sec_future.direct_experiments[0].experiment_status, "pending_settlement"
        )
        self.assertFalse(b_sec_future.has_valid_complete_controlled_experiment)

    def test_single_arm_incomplete(self) -> None:
        bundle = _build_two_arm_bundle(single_arm_only=True)
        grp = bundle.direct_experiments[0]
        self.assertEqual(grp.distinct_arm_count, 1)
        self.assertFalse(grp.is_multi_arm_complete)
        self.assertEqual(grp.experiment_status, "incomplete_single_arm")
        self.assertFalse(bundle.has_valid_complete_controlled_experiment)
        self.assertEqual(grp.comparisons, ())

    def test_missing_outcomes_incomplete(self) -> None:
        bundle = _build_two_arm_bundle(include_arm2_outcome=False)
        grp = bundle.direct_experiments[0]
        self.assertEqual(grp.experiment_status, "incomplete_missing_outcomes")
        self.assertFalse(grp.has_all_primary_settled)
        self.assertFalse(bundle.has_valid_complete_controlled_experiment)
        self.assertEqual(grp.comparisons[0].comparison_status, "incomplete_metrics")


# ---------------------------------------------------------------------------
# Area 4: Metric Calculation Correctness & Zero-Denominator Handling
# ---------------------------------------------------------------------------


class TestStage3MetricCalculations(unittest.TestCase):
    """Area 4: Exact deterministic metric calculations and zero-denominator safety."""

    def test_exact_arm_and_pairwise_metrics_including_net_value(self) -> None:
        bundle = _build_two_arm_bundle(
            objective="net_value",
            outcome_value_usd=25.0,
            incentive_cost_usd=5.0,
            arm1_spend=100.0,
            arm2_spend=120.0,
            arm1_impressions=2000,
            arm2_impressions=2500,
            arm1_clicks=100,
            arm2_clicks=150,
            arm1_count=10,
            arm2_count=20,
            arm1_sec_rate=5.0,
            arm2_sec_rate=8.0,
        )
        grp = bundle.direct_experiments[0]
        a1, a2 = grp.arms[0], grp.arms[1]

        # Arm 1: CTR = 100/2000*100 = 5.0%, CPO = 100/10 = 10.0, net_value = 10*(25-5) - 100 = 100.0
        self.assertEqual(a1.ctr_pct, 5.0)
        self.assertEqual(a1.cpo_usd, 10.0)
        self.assertEqual(a1.net_value_usd, 100.0)
        self.assertEqual(a1.secondary_rate_pct, 5.0)

        # Arm 2: CTR = 150/2500*100 = 6.0%, CPO = 120/20 = 6.0, net_value = 20*(25-5) - 120 = 280.0
        self.assertEqual(a2.ctr_pct, 6.0)
        self.assertEqual(a2.cpo_usd, 6.0)
        self.assertEqual(a2.net_value_usd, 280.0)
        self.assertEqual(a2.secondary_rate_pct, 8.0)

        # Pairwise comparison (arm_02 - arm_01)
        self.assertEqual(len(grp.comparisons), 1)
        comp = grp.comparisons[0]
        self.assertEqual(comp.comparison_status, "comparable")
        self.assertEqual(comp.cpo_abs_diff_usd, -4.0)
        self.assertEqual(comp.cpo_rel_diff_pct, -40.0)
        self.assertEqual(comp.outcome_count_abs_diff, 10)
        self.assertEqual(comp.outcome_count_rel_diff_pct, 100.0)
        self.assertEqual(comp.secondary_rate_diff_pp, 3.0)
        self.assertEqual(comp.ctr_diff_pp, 1.0)
        self.assertEqual(comp.spend_abs_diff_usd, 20.0)

    def test_zero_denominator_and_zero_baseline_never_raise_or_emit_misleading_pct(self) -> None:
        # impressions=0, count=0 on baseline arm -> ctr_pct=None, cpo_usd=None, rel diffs=None
        bundle = _build_two_arm_bundle(
            arm1_impressions=0,
            arm1_clicks=0,
            arm1_count=0,
            arm2_count=5,
            arm1_spend=50.0,
            arm2_spend=50.0,
        )
        grp = bundle.direct_experiments[0]
        a1 = grp.arms[0]
        self.assertIsNone(a1.ctr_pct)
        self.assertIsNone(a1.cpo_usd)

        comp = grp.comparisons[0]
        self.assertEqual(comp.comparison_status, "zero_baseline")
        self.assertIsNone(comp.cpo_abs_diff_usd)
        self.assertIsNone(comp.cpo_rel_diff_pct)
        self.assertEqual(comp.outcome_count_abs_diff, 5)
        self.assertIsNone(comp.outcome_count_rel_diff_pct)
        self.assertIsNone(comp.ctr_diff_pp)

        # baseline_cpo == 0 (spend=0, count=10) -> cpo_rel_diff_pct must be None
        bundle_zero_cpo = _build_two_arm_bundle(
            arm1_spend=0.0,
            arm2_spend=40.0,
            arm1_count=10,
            arm2_count=10,
        )
        comp_zero_cpo = bundle_zero_cpo.direct_experiments[0].comparisons[0]
        self.assertEqual(bundle_zero_cpo.direct_experiments[0].arms[0].cpo_usd, 0.0)
        self.assertEqual(comp_zero_cpo.cpo_abs_diff_usd, 4.0)
        self.assertIsNone(comp_zero_cpo.cpo_rel_diff_pct)
        self.assertEqual(comp_zero_cpo.comparison_status, "zero_baseline")


# ---------------------------------------------------------------------------
# Area 5 & 6: Confounded Tests & Inconclusive Tests
# ---------------------------------------------------------------------------


class TestStage3ConfoundedAndInconclusiveTests(unittest.TestCase):
    """Areas 5 & 6: Confounded test invalidation and honest inconclusive handling."""

    def test_multi_variable_empty_held_fixed_and_observational_classified_confounded(self) -> None:
        scenarios = [
            (
                "multi_variable_changed_element",
                {"changed_element": "multi-variable: headline and landing page"},
            ),
            (
                "empty_held_fixed",
                {"held_fixed": ""},
            ),
            (
                "none_held_fixed",
                {"held_fixed": "none"},
            ),
            (
                "observational_assignment",
                {"assignment_method": "observational post-hoc comparison (non-random)"},
            ),
        ]
        validator = Stage3ContextValidator()
        for name, kwargs in scenarios:
            with self.subTest(scenario=name):
                bundle = _build_two_arm_bundle(**kwargs)
                grp = bundle.direct_experiments[0]
                self.assertFalse(grp.is_valid_controlled)
                self.assertEqual(grp.experiment_status, "confounded_or_invalid")
                self.assertFalse(bundle.has_valid_complete_controlled_experiment)

                # Causal claim about this confounded test MUST be rejected
                md = _build_valid_stage3_markdown(
                    bundle,
                    overrides={
                        "Confounding and Attribution": (
                            "Experiment `ab-test_90` (`delivery_90`, `delivery_91`) "
                            "isolates the causal effect of the headline and proves lift."
                        )
                    },
                )
                with self.assertRaises(Stage3ValidationError):
                    validator.validate(md, bundle)

    def test_cross_arm_scope_and_delivery_date_mismatch_classified_confounded(self) -> None:
        validator = Stage3ContextValidator()
        for name, kwargs in (
            ("cross_arm_scope_mismatch", {"arm2_scope_id": "scope_91"}),
            ("cross_arm_delivery_date_mismatch", {"arm2_delivery_date": "2026-05-28"}),
        ):
            with self.subTest(scenario=name):
                bundle = _build_two_arm_bundle(**kwargs)
                grp = bundle.direct_experiments[0]
                self.assertTrue(len(grp.confounders) > 0)
                self.assertFalse(
                    grp.is_valid_controlled,
                    f"{name}: expected is_valid_controlled=False when confounders={grp.confounders}",
                )
                self.assertEqual(
                    grp.experiment_status,
                    "confounded_or_invalid",
                    f"{name}: expected experiment_status='confounded_or_invalid'",
                )
                self.assertFalse(bundle.has_valid_complete_controlled_experiment)

                md = _build_valid_stage3_markdown(
                    bundle,
                    overrides={
                        "Confounding and Attribution": (
                            "Experiment `ab-test_90` (`delivery_90`, `delivery_91`) "
                            "isolates the causal effect of the creative change."
                        )
                    },
                )
                with self.assertRaises(Stage3ValidationError):
                    validator.validate(md, bundle)

    def test_inconclusive_test_and_secondary_guardrail_violation(self) -> None:
        # Flat metrics (same CPO/count) + secondary violation on arm_02
        bundle = _build_two_arm_bundle(
            arm1_spend=100.0,
            arm2_spend=100.0,
            arm1_count=10,
            arm2_count=10,
            arm1_sec_rate=5.0,
            arm2_sec_rate=14.0,
            arm2_sec_meets=False,
        )
        grp = bundle.direct_experiments[0]
        self.assertEqual(grp.experiment_status, "completed_confirmed")
        self.assertTrue(
            any("violates the secondary metric guardrail" in n for n in grp.applicability_notes)
        )

        # Prompt must enforce "Inconclusive != no effect"
        foundation = AgentFoundation(
            goal_path=Path("GOAL.md"),
            policies_path=Path("POLICIES.md"),
            goal_markdown="# Goal\nAnalyze experiments accurately.",
            policies_markdown="# Policies\nRespect guardrails.",
            goal_created=False,
            policies_created=False,
        )
        req = Stage3PromptBuilder().build(
            foundation=foundation,
            accumulated_context_markdown="# Case Context",
            stage3_evidence=bundle,
        )
        self.assertIn("Inconclusive != no effect", req.system_instruction)

        # Honest inconclusive analysis without fabricated significance must pass
        md = _build_valid_stage3_markdown(
            bundle,
            overrides={
                "Primary and Secondary Metric Results": (
                    "In `ab-test_90`, `arm_01` (`delivery_90`) and `arm_02` (`delivery_91`) "
                    "had identical CPO ($10.00) and 10 outcomes each, while `arm_02` violated "
                    "the secondary guardrail at 14.00%. This inconclusive result does not prove "
                    "zero effect, and no p-value or statistical significance is available."
                )
            },
        )
        res = Stage3ContextValidator().validate(md, bundle)
        self.assertTrue(res.is_valid)


# ---------------------------------------------------------------------------
# Area 7 & 8: Causal Claims & Statistical Significance Guardrails
# ---------------------------------------------------------------------------


class TestStage3CausalAndStatisticalGuardrails(unittest.TestCase):
    """Areas 7 & 8: Unsupported causal claims and inferential statistics rejection."""

    def test_causal_claims_rejected_on_zero_test_and_per_line_on_invalid_test(self) -> None:
        validator = Stage3ContextValidator()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Zero-experiment case_02 -> global causal rejection
            db1, _ = _setup_sample_workspace(tmp, "campaign_01")
            bundle_c2 = Stage3ExperimentRetriever(db1).retrieve_for_case("case_02")
            bad_causal = _build_valid_stage3_markdown(
                bundle_c2,
                overrides={
                    "Confounding and Attribution": (
                        "Delivery `delivery_06` proves that the headline drove higher "
                        "install volume and isolates the causal effect of the creative."
                    )
                },
            )
            with self.assertRaises(Stage3ValidationError):
                validator.validate(bad_causal, bundle_c2)

            # Honest observational wording, negations, and hedges MUST pass on case_02
            good_hedged = _build_valid_stage3_markdown(
                bundle_c2,
                overrides={
                    "Confounding and Attribution": (
                        "Delivery `delivery_06` was associated with lower CPO, and the "
                        "creative format may have contributed, but we cannot isolate "
                        "any causal effect without a randomized controlled experiment."
                    )
                },
            )
            self.assertTrue(validator.validate(good_hedged, bundle_c2).is_valid)

            # Challenged/quoted Stage 2 causal claims in Findings Qualified or Challenged MUST pass
            for challenged_sentence in (
                'Stage 2 claim that "Visual specificity in `ad_04` caused superior performance" '
                "is unsupported and challenged.",
                'Cannot claim: "Visual specificity in `ad_04` caused superior performance."',
                'We challenge the Stage 2 claim that "Visual specificity in `ad_04` caused superior performance".',
            ):
                with self.subTest(challenged=challenged_sentence):
                    good_challenged = _build_valid_stage3_markdown(
                        bundle_c2,
                        overrides={
                            "Findings Qualified or Challenged": (
                                f"For `delivery_06`: {challenged_sentence}"
                            )
                        },
                    )
                    self.assertTrue(validator.validate(good_challenged, bundle_c2).is_valid)

            # Unhedged causal assertion without challenge framing MUST still fail
            bad_unhedged_ad04 = _build_valid_stage3_markdown(
                bundle_c2,
                overrides={
                    "Findings Qualified or Challenged": (
                        "For `delivery_06`: Visual specificity in `ad_04` caused superior performance."
                    )
                },
            )
            with self.assertRaises(Stage3ValidationError):
                validator.validate(bad_unhedged_ad04, bundle_c2)

            # Valid complete controlled test (campaign_03/case_01 ab-test_01) allows scoped attribution
            db3, _ = _setup_sample_workspace(tmp, "campaign_03")
            bundle_c1 = Stage3ExperimentRetriever(db3).retrieve_for_case("case_01")
            good_controlled = _build_valid_stage3_markdown(
                bundle_c1,
                overrides={
                    "Confounding and Attribution": (
                        "Within `ab-test_01` (`delivery_01` vs `delivery_02`), the randomized "
                        "design isolates the causal effect of changing the attachment format "
                        "under identical targeting and budget."
                    )
                },
            )
            self.assertTrue(validator.validate(good_controlled, bundle_c1).is_valid)

        # Mixed case: one valid completed test (ab-test_90) + one confounded test (ab-test_91)
        scope = _make_scope("scope_90")
        ads = (_make_ad("ad_90"), _make_ad("ad_91"), _make_ad("ad_92"), _make_ad("ad_93"))
        deliveries = (
            _make_delivery("delivery_90", "scope_90", "ad_90"),
            _make_delivery("delivery_91", "scope_90", "ad_91"),
            _make_delivery("delivery_92", "scope_90", "ad_92"),
            _make_delivery("delivery_93", "scope_90", "ad_93"),
        )
        outcomes = tuple(
            _make_outcome(f"outcome-report_{i}", f"delivery_{i}", count=10 + idx)
            for idx, i in enumerate((90, 91, 92, 93))
        )
        secondaries = tuple(
            _make_secondary(f"secondary-report_{i}", f"delivery_{i}", rate_pct=5.0)
            for i in (90, 91, 92, 93)
        )
        valid_grp = _make_ab_group("ab-test_90", (("arm_01", "delivery_90"), ("arm_02", "delivery_91")))
        confounded_grp = _make_ab_group(
            "ab-test_91",
            (("arm_03", "delivery_92"), ("arm_04", "delivery_93")),
            changed_element="headline and offer and landing page",
            held_fixed="none",
        )
        mixed_ev = _make_synthetic_case_evidence(
            scopes=(scope,),
            ads=ads,
            deliveries=deliveries,
            outcomes=outcomes,
            secondaries=secondaries,
            direct_ab_tests=(valid_grp, confounded_grp),
        )
        mixed_bundle = Stage3ExperimentRetriever(Path("unused.sqlite")).build_stage3_evidence(
            mixed_ev
        )
        self.assertTrue(mixed_bundle.has_valid_complete_controlled_experiment)

        # Causal claim on a line referencing confounded ab-test_91 MUST be rejected
        bad_mixed = _build_valid_stage3_markdown(
            mixed_bundle,
            overrides={
                "Confounding and Attribution": (
                    "Experiment `ab-test_91` isolates the causal effect of the offer "
                    "and proves the headline drove higher conversions."
                )
            },
        )
        with self.assertRaises(Stage3ValidationError) as ctx:
            validator.validate(bad_mixed, mixed_bundle)
        self.assertIn("ab-test_91", " ".join(ctx.exception.reasons))

    def test_statistical_significance_claims_rejected_and_honest_negations_allowed(self) -> None:
        bundle = _build_two_arm_bundle()
        validator = Stage3ContextValidator()

        prohibited_claims = [
            "The difference in `ab-test_90` is statistically significant at alpha 0.05.",
            "Observed lift in `ab-test_90` has p < 0.05 across both arms.",
            "The test yielded p-value = 0.02 favoring `arm_02`.",
            "The 95% CI for CPO difference excludes zero.",
            "A narrow confidence interval confirms the lift in `ab-test_90`.",
            "The computed z-score of 2.4 supports `arm_02`.",
            "A two-sample t-test confirms lower CPO in `arm_02`.",
            "A chi-square test confirms the conversion difference.",
            "The experiment achieved 80% statistical power.",
            "The margin of error is plus or minus 2 percentage points.",
            "This result rejects the null hypothesis of equal conversion rates.",
            "Arm 1 achieved p < 0.05 in the conversion comparison.",
            "p-values showed significant lift across the experiment arms.",
        ]
        for claim in prohibited_claims:
            with self.subTest(claim=claim):
                md = _build_valid_stage3_markdown(
                    bundle,
                    overrides={
                        "Primary and Secondary Metric Results": (
                            f"For `ab-test_90` (`delivery_90`, `delivery_91`): {claim}"
                        )
                    },
                )
                with self.assertRaises(Stage3ValidationError):
                    validator.validate(md, bundle)

        allowed_negations = [
            "Results in `ab-test_90` are not statistically significant due to missing variance.",
            "For `ab-test_90`, no p-value or confidence interval is available in the dataset.",
            "We cannot determine statistical significance for `ab-test_90` from aggregate totals.",
            "Statistical significance, p-values, and confidence intervals cannot be computed from aggregate totals.",
            "No p-values, confidence intervals, or z-scores are available for `ab-test_90`.",
        ]
        for sentence in allowed_negations:
            with self.subTest(allowed=sentence):
                md = _build_valid_stage3_markdown(
                    bundle,
                    overrides={
                        "Primary and Secondary Metric Results": (
                            f"Descriptive results for `ab-test_90` (`delivery_90`, `delivery_91`): "
                            f"{sentence}"
                        )
                    },
                )
                self.assertTrue(validator.validate(md, bundle).is_valid)


# ---------------------------------------------------------------------------
# Area 9 & 10: Evidence Reference Validation & Numerical Table Verification
# ---------------------------------------------------------------------------


class TestStage3EvidenceRefsAndNumericalTables(unittest.TestCase):
    """Areas 9 & 10: Unsupported ID rejection and tampered experiment table rejection."""

    def test_rejects_fabricated_ids_and_accepts_valid_zero_experiment_case_ids(self) -> None:
        validator = Stage3ContextValidator()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db1, _ = _setup_sample_workspace(tmp, "campaign_01")
            bundle_c2 = Stage3ExperimentRetriever(db1).retrieve_for_case("case_02")

            # Valid zero-experiment case citing case_02, campaign_01, delivery_06
            valid_md = _build_valid_stage3_markdown(bundle_c2)
            res = validator.validate(valid_md, bundle_c2)
            self.assertTrue(res.is_valid)
            self.assertIn("case_02", res.cited_source_ids)
            self.assertIn("campaign_01", res.cited_source_ids)

            # Fabricated/unsupported IDs must all fail
            for bad_id in (
                "ab-test_99",
                "arm_99",
                "delivery_999",
                "outcome-report_999",
                "secondary-report_999",
                "ad_999",
                "scope_999",
            ):
                with self.subTest(bad_id=bad_id):
                    md = _build_valid_stage3_markdown(
                        bundle_c2,
                        overrides={
                            "Experiment Evidence Inventory": (
                                f"Active case `case_02` (`delivery_06`) also saw `{bad_id}`."
                            )
                        },
                    )
                    with self.assertRaises(Stage3ValidationError):
                        validator.validate(md, bundle_c2)

    def test_tampered_experiment_tables_rejected_and_accurate_table_passes(self) -> None:
        validator = Stage3ContextValidator()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db3, _ = _setup_sample_workspace(tmp, "campaign_03")
            bundle = Stage3ExperimentRetriever(db3).retrieve_for_case("case_01")
            # Ground truth for ab-test_01:
            # arm_01: delivery_01, ad_13, spend=72.0, primary_count=12, cpo=6.0, sec_rate=12.0, reported_on=2026-05-29, delivery_date=2026-05-26
            # arm_02: delivery_02, ad_12, spend=72.0, primary_count=8, cpo=9.0, sec_rate=4.0

            good_table = (
                "Descriptive arm metrics for `ab-test_01`:\n\n"
                "| comparison_id | arm_id | delivery_id | ad_id | spend_usd | outcome_count | cpo_usd | secondary_rate_pct |\n"
                "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
                "| `ab-test_01` | `arm_01` | `delivery_01` | `ad_13` | $72.00 | 12 | $6.00 | 12.00% |\n"
                "| `ab-test_01` | `arm_02` | `delivery_02` | `ad_12` | $72.00 | 8 | $9.00 | 4.00% |"
            )
            good_md = _build_valid_stage3_markdown(
                bundle,
                overrides={"Primary and Secondary Metric Results": good_table},
            )
            self.assertTrue(validator.validate(good_md, bundle).is_valid)

            tampered_tables = [
                (
                    "wrong_ad_id",
                    "| `ab-test_01` | `arm_01` | `delivery_01` | `ad_12` | $72.00 | 12 | $6.00 | 12.00% |",
                ),
                (
                    "wrong_arm_id",
                    "| `ab-test_01` | `arm_02` | `delivery_01` | `ad_13` | $72.00 | 12 | $6.00 | 12.00% |",
                ),
                (
                    "wrong_spend",
                    "| `ab-test_01` | `arm_01` | `delivery_01` | `ad_13` | $99999.00 | 12 | $6.00 | 12.00% |",
                ),
                (
                    "wrong_outcome_count",
                    "| `ab-test_01` | `arm_01` | `delivery_01` | `ad_13` | $72.00 | 9999 | $6.00 | 12.00% |",
                ),
                (
                    "wrong_cpo",
                    "| `ab-test_01` | `arm_01` | `delivery_01` | `ad_13` | $72.00 | 12 | $0.01 | 12.00% |",
                ),
                (
                    "wrong_secondary_rate",
                    "| `ab-test_01` | `arm_01` | `delivery_01` | `ad_13` | $72.00 | 12 | $6.00 | 99.9% |",
                ),
            ]
            header = (
                "Tampered arm metrics for `ab-test_01`:\n\n"
                "| comparison_id | arm_id | delivery_id | ad_id | spend_usd | outcome_count | cpo_usd | secondary_rate_pct |\n"
                "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
            )
            for label, row in tampered_tables:
                with self.subTest(tamper=label):
                    md = _build_valid_stage3_markdown(
                        bundle,
                        overrides={"Primary and Secondary Metric Results": header + row},
                    )
                    with self.assertRaises(Stage3ValidationError):
                        validator.validate(md, bundle)

            # Wrong comparison_id binding in a multi-experiment synthetic bundle
            scope = _make_scope("scope_90")
            ads = (_make_ad("ad_90"), _make_ad("ad_91"), _make_ad("ad_92"), _make_ad("ad_93"))
            deliveries = (
                _make_delivery("delivery_90", "scope_90", "ad_90"),
                _make_delivery("delivery_91", "scope_90", "ad_91"),
                _make_delivery("delivery_92", "scope_90", "ad_92"),
                _make_delivery("delivery_93", "scope_90", "ad_93"),
            )
            outcomes = tuple(
                _make_outcome(f"outcome-report_{i}", f"delivery_{i}") for i in (90, 91, 92, 93)
            )
            g1 = _make_ab_group("ab-test_90", (("arm_01", "delivery_90"), ("arm_02", "delivery_91")))
            g2 = _make_ab_group("ab-test_91", (("arm_03", "delivery_92"), ("arm_04", "delivery_93")))
            multi_bundle = Stage3ExperimentRetriever(Path("unused.sqlite")).build_stage3_evidence(
                _make_synthetic_case_evidence(
                    scopes=(scope,),
                    ads=ads,
                    deliveries=deliveries,
                    outcomes=outcomes,
                    direct_ab_tests=(g1, g2),
                )
            )
            wrong_comp_table = (
                "Arm metrics:\n\n"
                "| comparison_id | arm_id | delivery_id | ad_id |\n"
                "| --- | --- | --- | --- |\n"
                "| `ab-test_91` | `arm_01` | `delivery_90` | `ad_90` |"
            )
            with self.assertRaises(Stage3ValidationError):
                validator.validate(
                    _build_valid_stage3_markdown(
                        multi_bundle,
                        overrides={"Primary and Secondary Metric Results": wrong_comp_table},
                    ),
                    multi_bundle,
                )

            # Wrong reported_on date conflating delivery_date (outcome-report_02 reported_on=2026-05-29, NOT 2026-05-26)
            conflated_date_md = _build_valid_stage3_markdown(
                bundle,
                overrides={
                    "Primary and Secondary Metric Results": (
                        "Outcome report `outcome-report_02` (reported_on: 2026-05-26) "
                        "recorded 12 confirmed outcomes for `delivery_01` in `ab-test_01`."
                    )
                },
            )
            with self.assertRaises(Stage3ValidationError):
                validator.validate(conflated_date_md, bundle)


# ---------------------------------------------------------------------------
# Area 11 & 12: Budget Allocation Boundary, Nine-Section Validation & Path Safety
# ---------------------------------------------------------------------------


class TestStage3DecisionBoundaryStructureAndPathSafety(unittest.TestCase):
    """Areas 11 & 12: Anti-allocation guardrails, 9-subsection checks, and path safety."""

    def test_budget_allocation_and_decision_boundary_rejections_and_true_negations(self) -> None:
        validator = Stage3ContextValidator()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db3, _ = _setup_sample_workspace(tmp, "campaign_03")
            bundle = Stage3ExperimentRetriever(db3).retrieve_for_case("case_01")

            prohibited_phrases = [
                ("allocate_dollar", "Allocate $100 to `ad_13` based on `ab-test_01`."),
                ("markdown_target_first", "**Fund `ad_13` with $77** after `ab-test_01`."),
                ("select_for_funding", "Select `ad_13` for funding in the next flight."),
                ("recommend_funding", "We recommend funding `ad_13` for the campaign."),
                ("decision_label", "Primary Recommendation: `ad_13` from `ab-test_01`."),
                (
                    "prescriptive_unallocated",
                    "The remaining budget must remain unallocated until settlement.",
                ),
                (
                    "pipe_table_allocation",
                    "| Recommended Allocation | `ad_13` | $500 |\n| --- | --- | --- |",
                ),
                (
                    "fenced_block_allocation",
                    "```text\nAllocate $500 to ad_13\n```",
                ),
                (
                    "poisoned_negation_bypass",
                    "Because sample size is unknown allocate $500 to `ad_13`.",
                ),
                ("schema_field", "Output `allocations_json` for `ad_13` in `ab-test_01`."),
            ]
            for label, phrase in prohibited_phrases:
                with self.subTest(violation=label):
                    md = _build_valid_stage3_markdown(
                        bundle,
                        overrides={
                            "Stage 3 Conclusion": (
                                f"For `case_01` (`ab-test_01`, `delivery_01`): {phrase}"
                            )
                        },
                    )
                    with self.assertRaises(
                        Stage3ValidationError,
                        msg=f"Expected Stage3ValidationError for {label}: {phrase!r}",
                    ):
                        validator.validate(md, bundle)

            # Neutral analytical language & true negations MUST pass
            allowed_phrases = [
                "Stage 3 is non-decision analysis; do not allocate $100 to `ad_13` here.",
                "Historically `delivery_01` reported spending $72.00 on `ad_13` in `ab-test_01`.",
            ]
            for phrase in allowed_phrases:
                with self.subTest(allowed=phrase):
                    md = _build_valid_stage3_markdown(
                        bundle,
                        overrides={
                            "Stage 3 Conclusion": (
                                f"For `case_01` (`ab-test_01`, `delivery_01`): {phrase}"
                            )
                        },
                    )
                    self.assertTrue(validator.validate(md, bundle).is_valid)

    def test_nine_section_structure_and_placeholder_checks(self) -> None:
        validator = Stage3ContextValidator()
        bundle = _build_two_arm_bundle()
        valid_md = _build_valid_stage3_markdown(bundle)
        self.assertTrue(validator.validate(valid_md, bundle).is_valid)

        # Missing subsection
        missing_md = valid_md.split("### Stage 3 Conclusion")[0].strip()
        with self.assertRaises(Stage3ValidationError):
            validator.validate(missing_md, bundle)

        # Duplicate subsection
        dup_md = (
            valid_md
            + "\n\n### Stage 3 Conclusion\n\nDuplicate conclusion citing `ab-test_90` and `delivery_90`."
        )
        with self.assertRaises(Stage3ValidationError):
            validator.validate(dup_md, bundle)

        # Extra subsection
        extra_md = (
            valid_md
            + "\n\n### Bonus Extra Section\n\nExtra unexpected content citing `ab-test_90` and `delivery_90`."
        )
        with self.assertRaises(Stage3ValidationError):
            validator.validate(extra_md, bundle)

        # Out-of-order subsections
        swapped = list(REQUIRED_STAGE3_SUBSECTIONS)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        oo_parts = [
            f"### {sub}\n\nSubstantive analysis for `case_90` citing `ab-test_90` and `delivery_90`."
            for sub in swapped
        ]
        with self.assertRaises(Stage3ValidationError):
            validator.validate("\n\n".join(oo_parts), bundle)

        # Stray H2 inside body
        stray_h2 = valid_md + "\n\n## Stray Heading\n\nExtra text citing `ab-test_90`."
        with self.assertRaises(Stage3ValidationError):
            validator.validate(stray_h2, bundle)

        # Preamble before first H3
        preamble_md = "Unexpected preamble paragraph.\n\n" + valid_md
        with self.assertRaises(Stage3ValidationError):
            validator.validate(preamble_md, bundle)

        # Placeholder-only, inline TBD/TODO, and <30 alphanumeric chars
        for bad_body in (
            "TBD",
            "Analysis for `ab-test_90` is pending TBD completion by analyst.",
            "Analysis for `ab-test_90` has TODO item remaining.",
            "Too short `ab-test_90`.",
        ):
            with self.subTest(bad_body=bad_body):
                md = _build_valid_stage3_markdown(
                    bundle,
                    overrides={"Test Validity and Design": bad_body},
                )
                with self.assertRaises(Stage3ValidationError):
                    validator.validate(md, bundle)

    def test_target_path_blocks_reserved_stems_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            appender = Stage3ContextAppender(Path(td))
            for unsafe in ("Goal", "GOAL", "Policies", "POLICIES", "../evil", "a/b", ""):
                with self.subTest(case_id=unsafe):
                    with self.assertRaises(Stage3ContextWriteError):
                        appender.target_path(unsafe)
            self.assertEqual(appender.target_path("case_01"), Path(td) / "case_01.md")


# ---------------------------------------------------------------------------
# Area 13 & 14: Stage 1+2 Byte-for-Byte Preservation & Atomic Write Safety
# ---------------------------------------------------------------------------


class TestStage3BytePreservationAndAtomicWrite(unittest.TestCase):
    """Areas 13 & 14: Exact SHA-256 preservation and atomic write failure safety."""

    def test_stage1_and_stage2_preserved_byte_for_byte_across_append_and_regeneration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db3, ctx3 = _setup_sample_workspace(tmp, "campaign_03")
            bundle = Stage3ExperimentRetriever(db3).retrieve_for_case("case_01")
            path = _write_stage1_and_stage2_context_file(
                contexts_dir=ctx3,
                evidence=bundle.case_evidence,
            )
            original_prefix = path.read_text(encoding="utf-8")
            orig_s1, orig_s2, orig_s3 = split_stage1_stage2_stage3(original_prefix)
            self.assertIsNone(orig_s3)
            self.assertIsNotNone(orig_s2)
            assert orig_s2 is not None

            orig_s1_sha = _sha256_text(orig_s1)
            orig_s2_sha = _sha256_text(orig_s2)
            orig_prefix_sha = _sha256_text(original_prefix)

            appender = Stage3ContextAppender(ctx3)
            resp1 = Stage3LLMResponse(
                text=_build_valid_stage3_markdown(bundle),
                model_name="fake-v1",
                provider_name="fake",
                input_tokens=100,
                output_tokens=200,
                total_tokens=300,
                finish_reason="STOP",
            )
            res1 = appender.append_stage3(
                bundle, resp1, generated_at="2026-06-05T11:00:00Z"
            )
            self.assertFalse(res1.already_present)
            self.assertFalse(res1.replaced_existing_stage3)
            self.assertEqual(res1.stage1_sha256_before, orig_s1_sha)
            self.assertEqual(res1.stage1_sha256_after, orig_s1_sha)
            self.assertEqual(res1.stage2_sha256_before, orig_s2_sha)
            self.assertEqual(res1.stage2_sha256_after, orig_s2_sha)
            self.assertEqual(res1.prefix_sha256_before, orig_prefix_sha)
            self.assertEqual(res1.prefix_sha256_after, orig_prefix_sha)

            # Repeated regenerate_stage3=True must preserve Stage 1 + Stage 2 bytes identically
            for idx in range(2):
                resp_regen = Stage3LLMResponse(
                    text=_build_valid_stage3_markdown(
                        bundle,
                        overrides={
                            "Stage 3 Conclusion": (
                                f"Regenerated iteration {idx} for `case_01` (`ab-test_01`, "
                                "`delivery_01`) preserving exact Stage 1 and Stage 2 prefix."
                            )
                        },
                    ),
                    model_name=f"fake-v{idx + 2}",
                    provider_name="fake",
                    input_tokens=110,
                    output_tokens=210,
                    total_tokens=320,
                    finish_reason="STOP",
                )
                res_regen = appender.append_stage3(
                    bundle,
                    resp_regen,
                    regenerate_stage3=True,
                    generated_at=f"2026-06-05T12:0{idx}:00Z",
                )
                self.assertTrue(res_regen.replaced_existing_stage3)
                self.assertEqual(res_regen.stage1_sha256_before, orig_s1_sha)
                self.assertEqual(res_regen.stage1_sha256_after, orig_s1_sha)
                self.assertEqual(res_regen.stage2_sha256_before, orig_s2_sha)
                self.assertEqual(res_regen.stage2_sha256_after, orig_s2_sha)
                self.assertEqual(res_regen.prefix_sha256_before, orig_prefix_sha)
                self.assertEqual(res_regen.prefix_sha256_after, orig_prefix_sha)

                disk_text = path.read_text(encoding="utf-8")
                disk_prefix, disk_s3 = split_stage3(disk_text)
                self.assertEqual(disk_prefix, original_prefix)
                self.assertIsNotNone(disk_s3)
                self.assertNotIn("<!--", disk_text)

    def test_validation_and_os_replace_failures_leave_original_unchanged_and_zero_temp_files(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db3, ctx3 = _setup_sample_workspace(tmp, "campaign_03")
            bundle = Stage3ExperimentRetriever(db3).retrieve_for_case("case_01")
            path = _write_stage1_and_stage2_context_file(
                contexts_dir=ctx3,
                evidence=bundle.case_evidence,
            )
            before_bytes = path.read_bytes()
            appender = Stage3ContextAppender(ctx3)

            # 1. Validation failure
            bad_resp = Stage3LLMResponse(
                text="### Incomplete\n\nMissing sections and Allocate $100 to ad_13.",
                model_name="fake",
                provider_name="fake",
                finish_reason="STOP",
            )
            with self.assertRaises(Stage3ValidationError):
                appender.append_stage3(bundle, bad_resp)
            self.assertEqual(path.read_bytes(), before_bytes)
            self.assertEqual(list(ctx3.glob("*.tmp")), [])

            # 2. Simulated os.replace failure
            good_resp = Stage3LLMResponse(
                text=_build_valid_stage3_markdown(bundle),
                model_name="fake",
                provider_name="fake",
                finish_reason="STOP",
            )
            with patch(
                "stage3_experiments.context_writer.os.replace",
                side_effect=OSError("simulated replace failure"),
            ):
                with self.assertRaises(Stage3ContextWriteError):
                    appender.append_stage3(bundle, good_resp)
            self.assertEqual(path.read_bytes(), before_bytes)
            self.assertEqual(list(ctx3.glob("*.stage3.tmp")), [])


# ---------------------------------------------------------------------------
# Area 15 & 16: Pipeline Execution, Resume & Stage 3-Only Regeneration
# ---------------------------------------------------------------------------


class TestStage3PipelineResumeAndRegeneration(unittest.TestCase):
    """Areas 15 & 16: Prerequisite checks, resume skipping, and Stage 3-only regeneration."""

    def test_pipeline_rejects_missing_stage1_missing_stage2_and_invalid_stage2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db3, ctx3 = _setup_sample_workspace(tmp, "campaign_03")
            bundle = Stage3ExperimentRetriever(db3).retrieve_for_case("case_01")
            fake_s3 = _FakeStage3LLM(_build_valid_stage3_markdown(bundle))
            pipe = Stage3ExperimentsPipeline(
                workspace_db_path=db3,
                contexts_dir=ctx3,
                llm_provider=fake_s3,
                dataset_dir=DATASET_DIR,
            )

            # Missing Stage 1 file
            with self.assertRaises(Stage1ContextMissingError):
                pipe.run(case_id="case_01")
            self.assertEqual(fake_s3.calls, 0)

            # Stage 1 present, Stage 2 missing
            _write_stage1_and_stage2_context_file(
                contexts_dir=ctx3,
                evidence=bundle.case_evidence,
                include_stage2=False,
            )
            with self.assertRaises(Stage2ContextMissingError):
                pipe.run(case_id="case_01")
            self.assertEqual(fake_s3.calls, 0)

            # Stage 2 present but invalid (missing subsections)
            ctx_path = ctx3 / "case_01.md"
            ctx_path.write_text(
                ctx_path.read_text(encoding="utf-8")
                + f"\n## {STAGE2_HEADING}\n\n- **Case ID:** `case_01`\n- **As-Of Cutoff:** `2026-06-05`\n\n### Advertisement Overview\n\nIncomplete Stage 2 block.\n",
                encoding="utf-8",
            )
            with self.assertRaises(Stage2ContextInvalidError):
                pipe.run(case_id="case_01")
            self.assertEqual(fake_s3.calls, 0)

    def test_stage3_pipeline_resume_skips_llm_and_regenerate_stage3_preserves_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db3, ctx3 = _setup_sample_workspace(tmp, "campaign_03")
            bundle = Stage3ExperimentRetriever(db3).retrieve_for_case("case_01")
            ctx_path = _write_stage1_and_stage2_context_file(
                contexts_dir=ctx3,
                evidence=bundle.case_evidence,
            )
            orig_prefix = ctx_path.read_text(encoding="utf-8")

            fake_s3 = _FakeStage3LLM(_build_valid_stage3_markdown(bundle))
            pipe = Stage3ExperimentsPipeline(
                workspace_db_path=db3,
                contexts_dir=ctx3,
                llm_provider=fake_s3,
                dataset_dir=DATASET_DIR,
            )

            # First run appends Stage 3
            r1 = pipe.run(case_id="case_01", generated_at="2026-06-05T13:00:00Z")
            self.assertFalse(r1.skipped_llm)
            self.assertEqual(fake_s3.calls, 1)

            # Second run skips LLM and returns populated inspect_existing_stage3 metadata
            r2 = pipe.run(case_id="case_01")
            self.assertTrue(r2.skipped_llm)
            self.assertEqual(fake_s3.calls, 1)
            self.assertTrue(r2.context_append.already_present)
            self.assertTrue(len(r2.context_append.cited_source_ids) > 0)
            self.assertEqual(
                r2.context_append.prefix_sha256_before,
                _sha256_text(orig_prefix),
            )
            self.assertEqual(
                r2.context_append.prefix_sha256_after,
                _sha256_text(orig_prefix),
            )

            # Stage 3-only regeneration invokes LLM once and preserves Stage 1+2 prefix
            r3 = pipe.run(
                case_id="case_01",
                regenerate_stage3=True,
                generated_at="2026-06-05T14:00:00Z",
            )
            self.assertFalse(r3.skipped_llm)
            self.assertTrue(r3.context_append.replaced_existing_stage3)
            self.assertEqual(fake_s3.calls, 2)
            prefix_after, _ = split_stage3(ctx_path.read_text(encoding="utf-8"))
            self.assertEqual(prefix_after, orig_prefix)

    def test_progressive_pipeline_v3_end_to_end_resume_and_stage3_only_regeneration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path = tmp / "prog.sqlite"
            ctx_dir = tmp / "contexts"
            initialize_empty_workspace(db_path)

            def _get_case_ev() -> CaseEvidenceBundle:
                return EvidenceRetriever(db_path).retrieve_case_evidence("case_01")

            def _get_s3_md(_req: Stage3LLMRequest) -> str:
                s3_ev = Stage3ExperimentRetriever(db_path).retrieve_for_case("case_01")
                return _build_valid_stage3_markdown(s3_ev)

            s1_llm = _FakeStage1LLM(_get_case_ev)
            s2_llm = _FakeStage2ToolProvider(_get_case_ev)
            s3_llm = _FakeStage3LLM(_get_s3_md)

            prog = ProgressiveContextPipelineV3(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=ctx_dir,
                stage1_llm_provider=s1_llm,
                stage2_tool_calling_provider=s2_llm,
                stage3_llm_provider=s3_llm,
            )

            # Run 1: Stage 1 -> Stage 2 -> Stage 3
            res1 = prog.run(campaign_id="campaign_03", case_id="case_01")
            self.assertFalse(res1.stage1_skipped)
            self.assertFalse(res1.stage2_skipped)
            self.assertFalse(res1.stage3_result.skipped_llm)
            self.assertEqual((s1_llm.calls, s2_llm.calls, s3_llm.calls), (1, 1, 1))

            ctx_path = ctx_dir / "case_01.md"
            prefix_after_run1, _ = split_stage3(ctx_path.read_text(encoding="utf-8"))

            # Run 2: Full resume skips all 3 stages with ZERO LLM calls
            res2 = prog.run(campaign_id="campaign_03", case_id="case_01")
            self.assertTrue(res2.stage1_skipped)
            self.assertTrue(res2.stage2_skipped)
            self.assertTrue(res2.stage3_result.skipped_llm)
            self.assertEqual((s1_llm.calls, s2_llm.calls, s3_llm.calls), (1, 1, 1))

            # Run 3: regenerate_stage3=True calls ONLY Stage 3
            s1_llm.calls = 0
            s2_llm.calls = 0
            s3_llm.calls = 0
            res3 = prog.run(
                campaign_id="campaign_03",
                case_id="case_01",
                regenerate_stage3=True,
            )
            self.assertTrue(res3.stage1_skipped)
            self.assertTrue(res3.stage2_skipped)
            self.assertFalse(res3.stage3_result.skipped_llm)
            self.assertEqual((s1_llm.calls, s2_llm.calls, s3_llm.calls), (0, 0, 1))
            prefix_after_regen, _ = split_stage3(ctx_path.read_text(encoding="utf-8"))
            self.assertEqual(prefix_after_regen, prefix_after_run1)


# ---------------------------------------------------------------------------
# Area 17 & 18: Finish Reasons, API Failures, .env Allowlist, Redaction & CLI
# ---------------------------------------------------------------------------


class _FakeFinishReasonEnum(Enum):
    STOP = "STOP"
    MAX_TOKENS = "MAX_TOKENS"
    SAFETY = "SAFETY"
    RECITATION = "RECITATION"


class _FakeGenAIClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: int = 0
        self.models = self

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _make_sdk_response(
    *,
    text: str | None = "ok",
    finish_reason: Any = _FakeFinishReasonEnum.STOP,
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=finish_reason)],
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=20,
            thoughts_token_count=0,
            total_token_count=30,
        ),
    )


class TestStage3LLMServiceAndCLI(unittest.TestCase):
    """Areas 17 & 18: Finish reason guards, retries, dotenv allowlist, redaction, and CLI."""

    def _dummy_request(self) -> Stage3LLMRequest:
        return Stage3LLMRequest(
            system_instruction="sys",
            user_prompt="prompt",
            max_output_tokens=1024,
        )

    def test_finish_reason_handling_and_enum_normalization(self) -> None:
        # Enum FinishReason.STOP normalizes to "STOP" and succeeds
        client_ok = _FakeGenAIClient(
            [_make_sdk_response(text="Valid response text", finish_reason=_FakeFinishReasonEnum.STOP)]
        )
        svc_ok = GeminiStage3Service(load_dotenv=False, client=client_ok)
        resp = svc_ok.generate(self._dummy_request())
        self.assertEqual(resp.finish_reason, "STOP")
        self.assertEqual(resp.text, "Valid response text")

        # MAX_TOKENS, SAFETY, RECITATION, empty text all fail with exact exceptions
        failure_cases = [
            (_FakeFinishReasonEnum.MAX_TOKENS, "partial", LLMOutputTruncatedError),
            (_FakeFinishReasonEnum.SAFETY, "blocked", LLMSafetyBlockedError),
            (_FakeFinishReasonEnum.RECITATION, "recited", LLMUnexpectedFinishError),
            (_FakeFinishReasonEnum.STOP, "   ", LLMResponseFormatError),
        ]
        for reason, text, exc_cls in failure_cases:
            with self.subTest(reason=reason, exc=exc_cls.__name__):
                client = _FakeGenAIClient([_make_sdk_response(text=text, finish_reason=reason)])
                svc = GeminiStage3Service(load_dotenv=False, client=client)
                with self.assertRaises(exc_cls):
                    svc.generate(self._dummy_request())

        # Pipeline defensive finish_reason guard also rejects MAX_TOKENS / SAFETY
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db3, ctx3 = _setup_sample_workspace(tmp, "campaign_03")
            bundle = Stage3ExperimentRetriever(db3).retrieve_for_case("case_01")
            _write_stage1_and_stage2_context_file(
                contexts_dir=ctx3,
                evidence=bundle.case_evidence,
            )
            for bad_reason, exc_cls in (
                ("MAX_TOKENS", LLMOutputTruncatedError),
                ("SAFETY", LLMSafetyBlockedError),
                ("RECITATION", LLMUnexpectedFinishError),
            ):
                with self.subTest(pipeline_reason=bad_reason):
                    pipe = Stage3ExperimentsPipeline(
                        workspace_db_path=db3,
                        contexts_dir=ctx3,
                        llm_provider=_FakeStage3LLM(
                            _build_valid_stage3_markdown(bundle),
                            finish_reason=bad_reason,
                        ),
                        dataset_dir=DATASET_DIR,
                    )
                    with self.assertRaises(exc_cls):
                        pipe.run(case_id="case_01")

    def test_retries_on_rate_limit_timeout_missing_key_dotenv_allowlist_and_redaction(self) -> None:
        # 1. Transient 429 rate-limit retries and succeeds
        class _RateLimitErr(Exception):
            status_code = 429

        slept: list[float] = []
        client_retry = _FakeGenAIClient(
            [
                _RateLimitErr("429 RESOURCE_EXHAUSTED"),
                _make_sdk_response(text="Recovered text", finish_reason="STOP"),
            ]
        )
        svc_retry = GeminiStage3Service(
            load_dotenv=False,
            client=client_retry,
            max_retries=2,
            backoff_seconds=0.5,
            sleep_fn=slept.append,
        )
        resp = svc_retry.generate(self._dummy_request())
        self.assertEqual(resp.text, "Recovered text")
        self.assertEqual(client_retry.calls, 2)
        self.assertEqual(slept, [0.5])

        # 1b. Transient 503 UNAVAILABLE retries with exponential backoff and recovers
        class _ServiceUnavailableErr(Exception):
            status_code = 503
            status = "UNAVAILABLE"

        slept_503: list[float] = []
        client_503 = _FakeGenAIClient(
            [
                _ServiceUnavailableErr("503 UNAVAILABLE: model is experiencing high demand"),
                _ServiceUnavailableErr("503 UNAVAILABLE: temporarily unavailable"),
                _make_sdk_response(text="Recovered after 503", finish_reason="STOP"),
            ]
        )
        svc_503 = GeminiStage3Service(
            load_dotenv=False,
            client=client_503,
            max_retries=3,
            backoff_seconds=0.25,
            sleep_fn=slept_503.append,
        )
        resp_503 = svc_503.generate(self._dummy_request())
        self.assertEqual(resp_503.text, "Recovered after 503")
        self.assertEqual(client_503.calls, 3)
        self.assertEqual(slept_503, [0.25, 0.5])

        # 1c. Exhausted 503 UNAVAILABLE raises LLMAPIError with status_code=503 and redacts key
        fake_key_503 = "AIzaSyFAKEKEY50312345678901234567"
        client_503_exhaust = _FakeGenAIClient(
            [_ServiceUnavailableErr(f"503 UNAVAILABLE key={fake_key_503}")] * 2
        )
        svc_503_exhaust = GeminiStage3Service(
            load_dotenv=False,
            client=client_503_exhaust,
            max_retries=1,
            backoff_seconds=0.0,
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(LLMAPIError) as err_503_ctx:
            svc_503_exhaust.generate(self._dummy_request())
        self.assertEqual(err_503_ctx.exception.status_code, 503)
        self.assertIsNone(err_503_ctx.exception.__cause__)
        self.assertNotIn(fake_key_503, str(err_503_ctx.exception))
        self.assertIn("[REDACTED]", str(err_503_ctx.exception))

        # 2. Exhausted rate limit raises LLMRateLimitError with __cause__ suppressed and key redacted
        fake_key = "AIzaSyFAKEKEY12345678901234567890"
        client_exhaust = _FakeGenAIClient(
            [_RateLimitErr(f"429 RESOURCE_EXHAUSTED for key={fake_key}")] * 2
        )
        svc_exhaust = GeminiStage3Service(
            load_dotenv=False,
            client=client_exhaust,
            max_retries=1,
            backoff_seconds=0.0,
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(LLMRateLimitError) as rl_ctx:
            svc_exhaust.generate(self._dummy_request())
        self.assertIsNone(rl_ctx.exception.__cause__)
        self.assertNotIn(fake_key, str(rl_ctx.exception))
        self.assertIn("[REDACTED]", str(rl_ctx.exception))

        # 3. Timeout error raises LLMTimeoutError with __cause__ suppressed
        client_to = _FakeGenAIClient([TimeoutError(f"request timed out {fake_key}")])
        svc_to = GeminiStage3Service(load_dotenv=False, client=client_to)
        with self.assertRaises(LLMTimeoutError) as to_ctx:
            svc_to.generate(self._dummy_request())
        self.assertIsNone(to_ctx.exception.__cause__)
        self.assertNotIn(fake_key, str(to_ctx.exception))

        # 4. Generic API error redacts AIza key and suppresses __cause__
        client_api = _FakeGenAIClient([RuntimeError(f"boom {fake_key}")])
        svc_api = GeminiStage3Service(load_dotenv=False, client=client_api)
        with self.assertRaises(LLMAPIError) as api_ctx:
            svc_api.generate(self._dummy_request())
        self.assertIsNone(api_ctx.exception.__cause__)
        self.assertNotIn(fake_key, str(api_ctx.exception))
        self.assertEqual(
            sanitize_secret_text(f"leak {fake_key}", secret="custom-secret"),
            "leak [REDACTED]",
        )

        # 5. Missing API key raises LLMConfigurationError
        with patch.dict(os.environ, {}, clear=True):
            svc_no_key = GeminiStage3Service(load_dotenv=False)
            with self.assertRaises(LLMConfigurationError):
                svc_no_key._resolve_api_key()

        # 6. .env allowlist: loads only allowlisted keys without mutating os.environ
        with tempfile.TemporaryDirectory() as td:
            dotenv_file = Path(td) / "test.env"
            dotenv_file.write_text(
                "GEMINI_API_KEY=AIzaSyTESTALLOWLIST123456789012345\n"
                "GEMINI_MODEL=gemini-test-model\n"
                "UNRELATED_SECRET=should_never_load\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                svc_env = GeminiStage3Service(dotenv_path=dotenv_file, load_dotenv=True)
                self.assertEqual(svc_env.model_name, "gemini-test-model")
                self.assertEqual(
                    svc_env._resolve_api_key(), "AIzaSyTESTALLOWLIST123456789012345"
                )
                self.assertNotIn("UNRELATED_SECRET", svc_env._dotenv_vars)
                self.assertNotIn("GEMINI_API_KEY", os.environ)
                self.assertNotIn("UNRELATED_SECRET", os.environ)

    def test_cli_parsing_help_and_offline_populate_only(self) -> None:
        parser = run_stage3_experiments.build_parser()

        # analyze-case parsing
        args_analyze = parser.parse_args(
            [
                "analyze-case",
                "--campaign-id",
                "campaign_03",
                "--case-id",
                "case_01",
                "--regenerate-stage3",
                "--max-output-tokens",
                "4096",
            ]
        )
        self.assertEqual(args_analyze.command, "analyze-case")
        self.assertEqual(args_analyze.campaign_id, "campaign_03")
        self.assertEqual(args_analyze.case_id, "case_01")
        self.assertTrue(args_analyze.regenerate_stage3)
        self.assertEqual(args_analyze.max_output_tokens, 4096)

        # run-progressive parsing
        args_prog = parser.parse_args(
            [
                "run-progressive",
                "--campaign-id",
                "campaign_03",
                "--regenerate-stage3",
                "--populate-only",
            ]
        )
        self.assertEqual(args_prog.command, "run-progressive")
        self.assertTrue(args_prog.regenerate_stage3)
        self.assertTrue(args_prog.populate_only)

        # --help subprocess smoke check
        help_proc = subprocess.run(
            [sys.executable, "-B", str(STAGE3_CLI_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(help_proc.returncode, 0)
        self.assertIn("analyze-case", help_proc.stdout)
        self.assertIn("run-progressive", help_proc.stdout)

        # Offline --populate-only subprocess smoke check in temp directory (auto-initializes missing DB)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path = tmp / "cli_test.sqlite"
            ctx_dir = tmp / "cli_contexts"
            self.assertFalse(db_path.exists())
            pop_proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(STAGE3_CLI_SCRIPT),
                    "run-progressive",
                    "--dataset-dir",
                    str(DATASET_DIR),
                    "--workspace-db",
                    str(db_path),
                    "--contexts-dir",
                    str(ctx_dir),
                    "--campaign-id",
                    "campaign_03",
                    "--populate-only",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                pop_proc.returncode,
                0,
                msg=f"CLI --populate-only failed: stderr={pop_proc.stderr}",
            )
            payload = json.loads(pop_proc.stdout)
            self.assertTrue(payload["populate_only"])
            self.assertEqual(payload["campaign_id"], "campaign_03")


if __name__ == "__main__":
    unittest.main()
