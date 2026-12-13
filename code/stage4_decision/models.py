"""Typed domain models, constants, and exceptions for Stage 4 Final Investment Decision."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
import json
from pathlib import Path
from typing import Any, Literal

from stage1_context.models import (
    AgentFoundation,
    Stage1RunResult,
    WorkspaceLoadResult,
)
from stage2_ads.models import Stage2RunResult
from stage3_experiments.models import Stage3RunResult

STAGE4_HEADING: str = "Stage 4 — Final Investment Decision"

OUTPUT_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

REQUIRED_STAGE4_SUBSECTIONS: tuple[str, ...] = (
    "Final Decision Summary",
    "Eligible Advertisements and Ranking",
    "Final Budget Allocations",
    "Unallocated Budget",
    "Proposed Experiments and Future Actions",
    "Excluded Advertisements and Constraints",
    "Stakeholder Questions and Answers",
    "Evidence and Calculations",
    "Decision Conclusion",
)

VALID_METRIC_STATUSES: frozenset[str] = frozenset(
    {"confirmed", "pending", "unavailable", "partial_window", "projected"}
)

DEFAULT_MAX_OUTPUT_TOKENS: int = 16384
DEFAULT_STAGE4_MAX_OUTPUT_TOKENS_ENV_VAR: str = "STAGE4_MAX_OUTPUT_TOKENS"

EvaluationMode = Literal["fast_stage4", "progressive"]


def format_usd_number(value: Decimal | float | int) -> int | float:
    """Format a USD amount as int when exact whole dollars, else float rounded to 2 decimals."""
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    rounded = dec.quantize(Decimal("0.01"))
    if rounded == rounded.to_integral_value():
        return int(rounded)
    return float(rounded)


def format_csv_number(value: Decimal | float | int) -> str:
    """Format a numeric CSV scalar (e.g. unallocated_budget_usd) cleanly without trailing .0."""
    num = format_usd_number(value)
    return str(num)


class Stage4DecisionError(Exception):
    """Base exception for Stage 4 Final Investment Decision errors."""


class Stage4ValidationError(Stage4DecisionError):
    """Raised when a Stage 4 decision record or Markdown fails deterministic policy checks."""

    def __init__(self, message: str, *, reasons: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.reasons: tuple[str, ...] = tuple(reasons)


class Stage4ContextWriteError(Stage4DecisionError):
    """Raised when Stage 4 atomic append persistence or integrity verification fails."""


class Stage3ContextMissingError(Stage4DecisionError):
    """Raised when the required Stage 3 section is missing in progressive mode."""


class Stage3ContextInvalidError(Stage4DecisionError):
    """Raised when the existing Stage 3 section fails structural or metadata validation."""


@dataclass(frozen=True)
class AllocationItem:
    """Single funded ad-scope allocation entry conforming to allocations_json."""

    ad_variant_id: str
    scope_id: str
    allocation_usd: int | float
    rank: int | None = None
    binding_constraint: str | None = None

    def to_output_dict(self) -> dict[str, Any]:
        """Serialize to the exact output_json.md allocations_json element schema."""
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
            "allocation_usd": format_usd_number(self.allocation_usd),
        }


@dataclass(frozen=True)
class DecisionMetricItem:
    """Primary and secondary metric assessment for one eligible-scope (ad, scope) candidate."""

    ad_variant_id: str
    scope_id: str
    spend_usd: float | None
    qualifying_outcomes: int | None
    primary_name: str
    primary_value: int | float | None
    primary_unit: str
    primary_status: str
    secondary_name: str
    secondary_value: float | None
    secondary_unit: str
    secondary_status: str
    secondary_operator: str
    secondary_limit: float
    secondary_meets_limit: bool | None
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_window_days: int | None = None
    secondary_settles_on: str | None = None
    primary_settles_on: str | None = None
    delivery_ids: tuple[str, ...] = ()
    outcome_report_ids: tuple[str, ...] = ()
    secondary_report_ids: tuple[str, ...] = ()
    qualifies_for_funding: bool = False
    disqualification_reason: str | None = None
    scope_cap_usd: float | None = None
    ad_cap_usd: float | None = None
    rank_key: tuple[Any, ...] = ()

    def to_output_dict(self) -> dict[str, Any]:
        """Serialize to the exact output_json.md decision_metrics_json element schema."""
        payload: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
        }
        if self.spend_usd is not None:
            payload["spend_usd"] = round(float(self.spend_usd), 2)
        if self.qualifying_outcomes is not None:
            payload["qualifying_outcomes"] = int(self.qualifying_outcomes)
        payload["primary"] = {
            "name": self.primary_name,
            "unit": self.primary_unit,
            "value": self.primary_value,
            "status": self.primary_status,
        }
        payload["secondary"] = {
            "name": self.secondary_name,
            "unit": self.secondary_unit,
            "value": self.secondary_value,
            "status": self.secondary_status,
            "limit": self.secondary_limit,
            "operator": self.secondary_operator,
            "meets_limit": self.secondary_meets_limit,
        }
        return payload


@dataclass(frozen=True)
class ExcludedCandidateRecord:
    """Non-funded eligible-scope candidate or ineligible-scope summary with exact reason."""

    ad_variant_id: str
    scope_id: str
    scope_eligible: int | None
    scope_type: str
    reason: str
    delivery_ids: tuple[str, ...] = ()
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary_value: int | float | None = None
    secondary_value: float | None = None
    secondary_status: str | None = None


@dataclass(frozen=True)
class PendingEvidenceItem:
    """Pending primary or secondary report at as_of with settlement and counterfactual impact."""

    ad_variant_id: str
    scope_id: str
    report_id: str
    delivery_id: str
    evidence_kind: Literal["primary", "secondary"]
    metric_name: str
    reported_on: str
    settles_on: str | None
    settles_on_or_before_deadline: bool | None
    would_beat_current_scope_winner: bool | None
    candidate_primary_value: int | float | None = None
    scope_winner_ad_id: str | None = None
    scope_winner_primary_value: int | float | None = None


@dataclass(frozen=True)
class VideoSegmentSummary:
    """Deterministic video retention and CTA click summary for a visible video segment."""

    segment_report_id: str
    delivery_id: str
    ad_id: str | None
    scope_id: str | None
    is_peer: bool
    segment_start_ms: int
    segment_end_ms: int
    timestamp_label: str
    playbacks_at_start: int | None
    playbacks_at_end: int | None
    cta_clicks: int | None
    retention_pct: float | None
    cta_clicks_per_100_playbacks: float | None
    reported_on: str


@dataclass(frozen=True)
class AnalyzedComparisonSeed:
    """Deterministic seed for an analyzed A/B test comparison from Stage 3 evidence."""

    comparison_id: str
    arms: tuple[str, ...]
    varied: tuple[str, ...]
    held_fixed: tuple[str, ...]
    is_valid_controlled: bool
    experiment_status: str
    arm_summaries: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class DeterministicDecisionPlan:
    """Exact policy-enforced allocation plan and supporting deterministic computations."""

    case_id: str
    campaign_id: str
    as_of: str
    decision_deadline: str
    budget_usd: int | float
    objective: str
    success_event: str
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float
    allocations: tuple[AllocationItem, ...]
    total_allocated_usd: int | float
    unallocated_budget_usd: int | float
    decision_metrics: tuple[DecisionMetricItem, ...]
    excluded_advertisements: tuple[ExcludedCandidateRecord, ...]
    pending_evidence: tuple[PendingEvidenceItem, ...]
    video_segment_summaries: tuple[VideoSegmentSummary, ...]
    baseline_evidence_refs: tuple[dict[str, str], ...]
    analyzed_comparisons_seed: tuple[AnalyzedComparisonSeed, ...]
    scope_caps_usd: dict[str, int | float] = field(default_factory=dict)
    ad_caps_usd: dict[tuple[str, str], int | float] = field(default_factory=dict)
    active_limit_ids: tuple[str, ...] = ()
    allowed_source_ids: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class Stage4LLMRequest:
    """Provider-agnostic Stage 4 LLM request (supports JSON output mode)."""

    system_instruction: str
    user_prompt: str
    temperature: float = 0.0
    max_output_tokens: int | None = DEFAULT_MAX_OUTPUT_TOKENS
    timeout_seconds: float | None = None
    response_mime_type: str | None = "application/json"


@dataclass(frozen=True)
class Stage4LLMResponse:
    """Provider-agnostic Stage 4 LLM response with token usage metadata."""

    text: str
    model_name: str
    provider_name: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    thoughts_tokens: int | None = None


@dataclass(frozen=True)
class Stage4DecisionRecord:
    """Complete scored decision record corresponding to one row of output.csv."""

    case_id: str
    allocations: tuple[AllocationItem, ...]
    unallocated_budget_usd: int | float
    decision_metrics: tuple[DecisionMetricItem, ...]
    creative_recommendations: tuple[dict[str, Any], ...]
    comparisons: tuple[dict[str, Any], ...]
    evidence_refs: tuple[dict[str, str], ...]
    rationale: str
    stakeholder_answers: tuple[dict[str, Any], ...] = ()
    decision_conclusion: str = ""

    def to_csv_row(self) -> dict[str, str]:
        """Format as an exact 8-column dictionary conforming to output_json.md."""
        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(
                [item.to_output_dict() for item in self.allocations],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "unallocated_budget_usd": format_csv_number(self.unallocated_budget_usd),
            "decision_metrics_json": json.dumps(
                [item.to_output_dict() for item in self.decision_metrics],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "creative_recommendations_json": json.dumps(
                list(self.creative_recommendations),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "comparisons_json": json.dumps(
                list(self.comparisons),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "evidence_refs_json": json.dumps(
                list(self.evidence_refs),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "rationale": self.rationale.strip(),
        }


@dataclass(frozen=True)
class Stage4ValidationResult:
    """Validation outcome for a Stage 4 decision record and rendered Markdown."""

    is_valid: bool
    cited_source_ids: tuple[str, ...]
    subsections_found: tuple[str, ...]
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Stage4AppendResult:
    """Summary of an atomically persisted Stage 4 context write/append."""

    case_id: str
    campaign_id: str
    output_path: Path
    already_present: bool
    replaced_existing_stage4: bool
    standalone_mode: bool
    cited_source_ids: tuple[str, ...]
    generated_at: str
    prefix_sha256_before: str
    prefix_sha256_after: str


@dataclass(frozen=True)
class Stage4RunResult:
    """End-to-end execution result of Stage 4 Final Investment Decision for a single case."""

    campaign_id: str
    case_id: str
    as_of: str
    record: Stage4DecisionRecord
    plan: DeterministicDecisionPlan
    validation: Stage4ValidationResult
    verdict: CaseEvaluationVerdict
    context_append: Stage4AppendResult | None
    skipped_llm: bool
    model_name: str | None
    provider_name: str | None
    input_tokens: int | None
    output_tokens: int | None
    thoughts_tokens: int | None
    total_tokens: int | None
    llm_calls: int = 1
    foundation: AgentFoundation | None = None


@dataclass(frozen=True)
class ProgressiveRunResultV4:
    """End-to-end execution result of Stage 0 -> 1 -> 2 -> 3 -> 4 progressive pipeline."""

    campaign_id: str
    case_id: str
    as_of: str
    foundation: AgentFoundation
    stage1_skipped: bool
    stage1_result: Stage1RunResult | None
    stage2_skipped: bool
    stage2_result: Stage2RunResult | None
    stage3_skipped: bool
    stage3_result: Stage3RunResult | None
    stage4_result: Stage4RunResult
    workspace_load: WorkspaceLoadResult | None = None


@dataclass(frozen=True)
class CaseEvaluationVerdict:
    """Evaluator verdict for one scored case (Evidence / Reasoning / Decision)."""

    case_id: str
    campaign_id: str
    verdict: Literal["PASS", "FAIL"]
    evidence_passed: bool
    reasoning_passed: bool
    decision_passed: bool
    findings: tuple[str, ...] = ()
    ground_truth_allocations_match: bool | None = None
    ground_truth_unallocated_match: bool | None = None
    ground_truth_metrics_match: bool | None = None


@dataclass(frozen=True)
class BatchEvalSummary:
    """Summary of a full batch evaluation run producing output.csv and evaluation reports."""

    requests_csv: Path
    output_csv: Path
    evaluation_md: Path
    usage_report_md: Path
    mode: EvaluationMode
    total_cases: int
    completed_cases: int
    passed_cases: int
    failed_cases: int
    resumed_cases: int
    total_llm_calls: int
    total_input_tokens: int
    total_output_tokens: int
    total_thoughts_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    verdicts: tuple[CaseEvaluationVerdict, ...] = ()


__all__ = [
    "STAGE4_HEADING",
    "OUTPUT_CSV_COLUMNS",
    "REQUIRED_STAGE4_SUBSECTIONS",
    "VALID_METRIC_STATUSES",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_STAGE4_MAX_OUTPUT_TOKENS_ENV_VAR",
    "EvaluationMode",
    "format_usd_number",
    "format_csv_number",
    "Stage4DecisionError",
    "Stage4ValidationError",
    "Stage4ContextWriteError",
    "Stage3ContextMissingError",
    "Stage3ContextInvalidError",
    "AllocationItem",
    "DecisionMetricItem",
    "ExcludedCandidateRecord",
    "PendingEvidenceItem",
    "VideoSegmentSummary",
    "AnalyzedComparisonSeed",
    "DeterministicDecisionPlan",
    "Stage4LLMRequest",
    "Stage4LLMResponse",
    "Stage4DecisionRecord",
    "Stage4ValidationResult",
    "Stage4AppendResult",
    "Stage4RunResult",
    "ProgressiveRunResultV4",
    "CaseEvaluationVerdict",
    "BatchEvalSummary",
]
