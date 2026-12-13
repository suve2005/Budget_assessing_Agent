"""Typed domain models, constants, and exceptions for Stage 3 Experiment Analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from stage1_context.models import (
    AgentFoundation,
    CaseEvidenceBundle,
    Stage1RunResult,
    WorkspaceLoadResult,
)
from stage2_ads.models import Stage2RunResult

STAGE3_HEADING: str = "Stage 3 — Experiment Analysis"

REQUIRED_STAGE3_SUBSECTIONS: tuple[str, ...] = (
    "Experiment Evidence Inventory",
    "Test Validity and Design",
    "Primary and Secondary Metric Results",
    "Confounding and Attribution",
    "Applicability to the Current Campaign",
    "Findings Confirmed",
    "Findings Qualified or Challenged",
    "Remaining Uncertainty and Evidence Gaps",
    "Stage 3 Conclusion",
)

DEFAULT_MAX_OUTPUT_TOKENS: int = 16384
DEFAULT_STAGE3_MAX_OUTPUT_TOKENS_ENV_VAR: str = "STAGE3_MAX_OUTPUT_TOKENS"

OutcomeStatus = Literal["available", "pending", "missing"]
ComparisonStatus = Literal[
    "comparable", "unsettled", "incomplete_metrics", "zero_baseline"
]
ExperimentStatus = Literal[
    "completed_confirmed",
    "pending_settlement",
    "incomplete_single_arm",
    "incomplete_missing_outcomes",
    "confounded_or_invalid",
    "peer_quarantined",
]


class Stage3ExperimentsError(Exception):
    """Base exception for Stage 3 Experiment Analysis errors."""


class Stage2ContextMissingError(Stage3ExperimentsError):
    """Raised when the required Stage 2 section is missing from the case context file."""


class Stage2ContextInvalidError(Stage3ExperimentsError):
    """Raised when the existing Stage 2 section fails structural or metadata validation."""


class Stage3ValidationError(Stage3ExperimentsError):
    """Raised when generated Stage 3 Markdown fails structural, grounding, or policy checks."""

    def __init__(self, message: str, *, reasons: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.reasons: tuple[str, ...] = tuple(reasons)


class Stage3ContextWriteError(Stage3ExperimentsError):
    """Raised when Stage 3 atomic append persistence or integrity verification fails."""


@dataclass(frozen=True)
class ExperimentArmView:
    """Deterministic joined view of one A/B test arm grounded in workspace SQLite records."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    ad_id: str | None
    brand: str | None
    ad_source: str | None
    scope_id: str | None
    scope_type: str | None
    eligible: int | None
    country: str | None
    region: str | None
    audience: str | None
    platform: str | None
    channel: str | None
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    delivery_date: str | None
    spend_usd: float | None
    impressions: int | None
    clicks: int | None
    ctr_pct: float | None
    interactions: int | None
    video_starts: int | None
    assignment_method: str | None
    changed_element: str | None
    held_fixed: str | None
    reported_on: str
    primary_outcome_report_id: str | None
    primary_outcome_event: str | None
    primary_outcome_count: int | None
    primary_outcome_status: OutcomeStatus
    primary_outcome_reported_on: str | None
    primary_outcome_settles_on: str | None
    cpo_usd: float | None
    net_value_usd: float | None
    secondary_report_id: str | None
    secondary_metric: str | None
    secondary_numerator: int | None
    secondary_denominator: int | None
    secondary_rate_pct: float | None
    secondary_meets_limit: bool | None
    secondary_status: OutcomeStatus
    secondary_reported_on: str | None
    secondary_settles_on: str | None
    secondary_window_days: int | None


@dataclass(frozen=True)
class ExperimentMetricComparison:
    """Deterministic pairwise metric comparison between two arms of an experiment.

    Rates (secondary metric rate, CTR) are strictly compared using percentage-point
    differences (treatment - baseline), never relative percent changes. No inferential
    statistics (p-values, z-scores, t-tests, confidence intervals) are computed.
    """

    comparison_id: str
    baseline_arm_id: str
    treatment_arm_id: str
    baseline_delivery_id: str
    treatment_delivery_id: str
    cpo_abs_diff_usd: float | None
    cpo_rel_diff_pct: float | None
    outcome_count_abs_diff: int | None
    outcome_count_rel_diff_pct: float | None
    secondary_rate_diff_pp: float | None
    ctr_diff_pp: float | None
    spend_abs_diff_usd: float | None
    comparison_status: ComparisonStatus
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExperimentGroupView:
    """Grouped A/B test experiment with deterministic validity, settlement, and arm comparisons."""

    comparison_id: str
    is_peer: bool
    reported_on: str
    assignment_method: str | None
    changed_element: str | None
    held_fixed: str | None
    arms: tuple[ExperimentArmView, ...]
    distinct_arm_count: int
    is_multi_arm_complete: bool
    has_all_primary_settled: bool
    has_all_secondary_settled: bool
    is_valid_controlled: bool
    experiment_status: ExperimentStatus
    validity_reasons: tuple[str, ...] = ()
    confounders: tuple[str, ...] = ()
    applicability_notes: tuple[str, ...] = ()
    comparisons: tuple[ExperimentMetricComparison, ...] = ()


@dataclass(frozen=True)
class Stage3EvidenceBundle:
    """Complete deterministic Stage 3 experiment evidence package for a single active case."""

    case_id: str
    campaign_id: str
    as_of: str
    case_evidence: CaseEvidenceBundle
    direct_experiments: tuple[ExperimentGroupView, ...]
    peer_experiments: tuple[ExperimentGroupView, ...]
    has_valid_complete_controlled_experiment: bool
    allowed_source_ids: frozenset[str]


@dataclass(frozen=True)
class Stage3ValidationResult:
    """Validation outcome for generated Stage 3 analytical Markdown."""

    is_valid: bool
    cited_source_ids: tuple[str, ...]
    subsections_found: tuple[str, ...]
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Stage3AppendResult:
    """Summary of an atomically persisted Stage 3 append to workspace/contexts/{case_id}.md."""

    case_id: str
    campaign_id: str
    output_path: Path
    already_present: bool
    replaced_existing_stage3: bool
    cited_source_ids: tuple[str, ...]
    generated_at: str
    stage1_sha256_before: str
    stage1_sha256_after: str
    stage2_sha256_before: str
    stage2_sha256_after: str
    prefix_sha256_before: str
    prefix_sha256_after: str


@dataclass(frozen=True)
class Stage3RunResult:
    """End-to-end execution result of Stage 3 Experiment Analysis."""

    campaign_id: str
    case_id: str
    as_of: str
    context_append: Stage3AppendResult
    skipped_llm: bool
    model_name: str | None
    provider_name: str | None
    input_tokens: int | None
    output_tokens: int | None
    thoughts_tokens: int | None
    tool_use_prompt_tokens: int | None
    total_tokens: int | None
    foundation: AgentFoundation | None = None


@dataclass(frozen=True)
class Stage3LLMRequest:
    """Provider-agnostic Stage 3 LLM text-generation request."""

    system_instruction: str
    user_prompt: str
    temperature: float = 0.0
    max_output_tokens: int | None = DEFAULT_MAX_OUTPUT_TOKENS
    timeout_seconds: float | None = None


@dataclass(frozen=True)
class Stage3LLMResponse:
    """Provider-agnostic Stage 3 LLM generation response."""

    text: str
    model_name: str
    provider_name: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    thoughts_tokens: int | None = None


@dataclass(frozen=True)
class ProgressiveRunResultV3:
    """End-to-end execution result of Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 pipeline."""

    campaign_id: str
    case_id: str
    as_of: str
    foundation: AgentFoundation
    stage1_skipped: bool
    stage1_result: Stage1RunResult | None
    stage2_skipped: bool
    stage2_result: Stage2RunResult | None
    stage3_result: Stage3RunResult
    workspace_load: WorkspaceLoadResult | None = None


__all__ = [
    # Constants
    "STAGE3_HEADING",
    "REQUIRED_STAGE3_SUBSECTIONS",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_STAGE3_MAX_OUTPUT_TOKENS_ENV_VAR",
    # Type aliases
    "OutcomeStatus",
    "ComparisonStatus",
    "ExperimentStatus",
    # Exceptions
    "Stage3ExperimentsError",
    "Stage2ContextMissingError",
    "Stage2ContextInvalidError",
    "Stage3ValidationError",
    "Stage3ContextWriteError",
    # Domain models
    "ExperimentArmView",
    "ExperimentMetricComparison",
    "ExperimentGroupView",
    "Stage3EvidenceBundle",
    "Stage3ValidationResult",
    "Stage3AppendResult",
    "Stage3RunResult",
    "Stage3LLMRequest",
    "Stage3LLMResponse",
    "ProgressiveRunResultV3",
]
