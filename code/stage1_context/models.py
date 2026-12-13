"""Typed domain models, constants, and exceptions for Stage 1 Case Context Preparation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

from campaign_prep.models import (
    AbTestRecord,
    AdLimitRecord,
    AdMediaAsset,
    AdRecord,
    CaseRequest,
    CaseScopeRecord,
    DeliveryRecord,
    OutcomeReportRecord,
    SecondaryReportRecord,
    VideoSegmentMetricRecord,
)

SAMPLE_REQUESTS_FILENAME: str = "sample_marketing_requests.csv"
DEFAULT_CONTEXTS_DIR: Path = Path("workspace") / "contexts"
DEFAULT_GEMINI_MODEL: str = "gemini-3.8-flash"
GOAL_FILENAME: str = "GOAL.md"
POLICIES_FILENAME: str = "POLICIES.md"
RESERVED_CONTEXT_STEMS: frozenset[str] = frozenset({"goal", "policies"})

REQUIRED_CONTEXT_SECTIONS: tuple[str, ...] = (
    "Case Understanding",
    "Campaign Understanding",
    "Evidence Findings",
    "Promising Advertisements",
    "Eligibility and Spending Constraints",
    "Secondary Metric Assessment",
    "Risks and Uncertainties",
    "Decision Considerations",
    "Evidence References",
)

_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


def natural_sort_key(value: str) -> tuple[tuple[int, int | str], ...]:
    """Return a deterministic natural sort key (e.g. case_2 < case_10)."""
    parts: list[tuple[int, int | str]] = []
    for token in _NATURAL_SPLIT_RE.split(value):
        if not token:
            continue
        if token.isdigit():
            parts.append((0, int(token)))
        else:
            parts.append((1, token))
    return tuple(parts)


class Stage1ContextError(Exception):
    """Base exception for Stage 1 Case Context Preparation errors."""


class AgentInitializationError(Stage1ContextError):
    """Raised when permanent agent foundation files (GOAL.md / POLICIES.md) cannot be initialized or validated."""


class WorkspaceConflictError(Stage1ContextError):
    """Raised when workspace state conflicts with single-campaign population invariants."""


class WorkspaceNotPopulatedError(Stage1ContextError):
    """Raised when a Stage 1 read requires a populated campaign workspace that is empty."""


class CaseNotFoundError(Stage1ContextError):
    """Raised when a requested case_id does not exist in the workspace."""


class LLMServiceError(Stage1ContextError):
    """Base exception for LLM provider invocation and configuration errors."""


class LLMConfigurationError(LLMServiceError):
    """Raised when the LLM provider SDK, API key, or configuration is missing or invalid."""


class LLMRateLimitError(LLMServiceError):
    """Raised when the LLM provider rate-limits requests even after configured retries."""


class LLMTimeoutError(LLMServiceError):
    """Raised when an LLM request times out."""


class LLMAPIError(LLMServiceError):
    """Raised when the LLM provider returns a non-retryable API error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code: int | None = status_code


class LLMResponseFormatError(LLMServiceError):
    """Raised when the LLM provider returns an empty or unusable response payload."""


class LLMOutputTruncatedError(LLMResponseFormatError):
    """Raised when generation stopped because the output-token budget was exhausted (MAX_TOKENS)."""


class LLMSafetyBlockedError(LLMResponseFormatError):
    """Raised when the provider blocked/stopped the response for safety reasons (SAFETY)."""


class LLMUnexpectedFinishError(LLMResponseFormatError):
    """Raised when generation ended with a non-success finish reason other than MAX_TOKENS/SAFETY."""


class ContextValidationError(Stage1ContextError):
    """Raised when generated Stage 1 context Markdown fails structural or grounding checks."""

    def __init__(self, message: str, *, reasons: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.reasons: tuple[str, ...] = tuple(reasons)


class ContextFileExistsError(Stage1ContextError):
    """Raised when a target case context file already exists and regenerate=False."""

    def __init__(self, path: Path, message: str | None = None) -> None:
        self.path: Path = Path(path)
        super().__init__(
            message
            or f"Context file already exists and regenerate=False: {self.path}"
        )


@dataclass(frozen=True)
class AgentFoundation:
    """Validated permanent agent foundation documents (GOAL.md and POLICIES.md)."""

    goal_path: Path
    policies_path: Path
    goal_markdown: str
    policies_markdown: str
    goal_created: bool = False
    policies_created: bool = False


@dataclass(frozen=True)
class WorkspaceLoadResult:
    """Outcome summary of populating a single campaign into the workspace SQLite database."""

    campaign_id: str
    request_dataset: str
    already_populated: bool
    loaded_at: str
    row_counts: dict[str, int]


@dataclass(frozen=True)
class ScopedDeliveryView:
    """Historical delivery record enriched with its scope classification."""

    delivery: DeliveryRecord
    scope_type: Literal["case", "peer"]
    scope_eligible: int | None


@dataclass(frozen=True)
class ClassifiedAdLimit:
    """Visible ad limit record classified by applicability and temporal activation status."""

    record: AdLimitRecord
    applies_to: Literal["scope_wide", "ad_specific"]
    temporal_status: Literal["active", "future_effective"]
    is_active_at_as_of: bool
    effective_on_or_before_deadline: bool | None


@dataclass(frozen=True)
class ClassifiedOutcomeReport:
    """Visible outcome or funnel report classified by settlement status and relevance."""

    record: OutcomeReportRecord
    status: Literal["available", "pending"]
    matches_success_event: bool
    is_latest_snapshot: bool
    settles_on_or_before_deadline: bool | None


@dataclass(frozen=True)
class ClassifiedSecondaryReport:
    """Visible secondary metric report classified by settlement status and threshold check."""

    record: SecondaryReportRecord
    status: Literal["available", "pending"]
    matches_case_metric: bool
    is_latest_snapshot: bool
    rate_pct: float | None
    meets_limit: bool | None
    settles_on_or_before_deadline: bool | None


@dataclass(frozen=True)
class MissingEvidenceGap:
    """Explicit gap record for a visible direct delivery lacking outcome or secondary evidence."""

    delivery_id: str
    ad_id: str
    scope_id: str
    evidence_kind: Literal["outcome", "secondary"]
    expected_metric: str
    status: Literal["unavailable"]
    reason: str


@dataclass(frozen=True)
class AbTestGroup:
    """Grouped visible A/B test arms sharing a comparison_id."""

    comparison_id: str
    reported_on: str
    assignment_method: str | None
    changed_element: str | None
    held_fixed: str | None
    arms: tuple[AbTestRecord, ...]
    distinct_arm_count: int
    is_multi_arm_complete: bool


@dataclass(frozen=True)
class CaseEvidenceBundle:
    """As-of filtered, scope-isolated evidence package retrieved for a single case."""

    case: CaseRequest
    campaign_id: str
    brand_slug: str
    campaign_title: str
    brief_path: str
    eligible_scopes: tuple[CaseScopeRecord, ...]
    ineligible_scopes: tuple[CaseScopeRecord, ...]
    unknown_eligibility_scopes: tuple[CaseScopeRecord, ...]
    peer_scopes: tuple[CaseScopeRecord, ...]
    direct_ad_limits: tuple[ClassifiedAdLimit, ...]
    peer_ad_limits: tuple[ClassifiedAdLimit, ...]
    direct_deliveries: tuple[ScopedDeliveryView, ...]
    peer_deliveries: tuple[ScopedDeliveryView, ...]
    direct_outcome_reports: tuple[ClassifiedOutcomeReport, ...]
    peer_outcome_reports: tuple[ClassifiedOutcomeReport, ...]
    direct_secondary_reports: tuple[ClassifiedSecondaryReport, ...]
    peer_secondary_reports: tuple[ClassifiedSecondaryReport, ...]
    missing_evidence_gaps: tuple[MissingEvidenceGap, ...]
    direct_ab_tests: tuple[AbTestGroup, ...]
    peer_ab_tests: tuple[AbTestGroup, ...]
    direct_video_segments: tuple[VideoSegmentMetricRecord, ...]
    peer_video_segments: tuple[VideoSegmentMetricRecord, ...]
    campaign_ads: tuple[AdRecord, ...]
    peer_ads: tuple[AdRecord, ...]
    ad_media_assets: tuple[AdMediaAsset, ...]
    valid_source_ids: frozenset[str]
    excluded_post_as_of_counts: dict[str, int]
    excluded_post_as_of_source_ids: frozenset[str]


@dataclass(frozen=True)
class BriefSectionExcerpt:
    """Selected verbatim excerpt from a campaign brief section with selection rationale."""

    heading: str
    content: str
    selection_reason: str


@dataclass(frozen=True)
class ExtractedBriefContext:
    """Filtered campaign brief context containing only case-relevant verbatim excerpts."""

    campaign_id: str
    brand_slug: str
    title: str
    brief_path: str
    relevant_sections: tuple[BriefSectionExcerpt, ...]
    omitted_items: tuple[str, ...]


@dataclass(frozen=True)
class LLMRequest:
    """Provider-agnostic LLM generation request."""

    system_instruction: str
    user_prompt: str
    temperature: float = 0.0
    max_output_tokens: int | None = 4096
    timeout_seconds: float | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Provider-agnostic LLM generation response with optional token usage metadata."""

    text: str
    model_name: str
    provider_name: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    thoughts_tokens: int | None = None


@dataclass(frozen=True)
class ContextValidationResult:
    """Validation outcome for a generated Stage 1 Markdown context document."""

    is_valid: bool
    cited_source_ids: tuple[str, ...]
    sections_found: tuple[str, ...]


@dataclass(frozen=True)
class ContextWriteResult:
    """Summary of an atomically persisted Stage 1 Markdown context file."""

    case_id: str
    campaign_id: str
    output_path: Path
    overwrote_existing: bool
    cited_source_ids: tuple[str, ...]
    generated_at: str
    goal_path: Path | None = None
    policies_path: Path | None = None


@dataclass(frozen=True)
class Stage1RunResult:
    """End-to-end execution result of the Stage 1 Case Context Preparation pipeline."""

    campaign_id: str
    case_id: str
    as_of: str
    workspace_load: WorkspaceLoadResult
    context_write: ContextWriteResult
    model_name: str
    provider_name: str
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    foundation: AgentFoundation | None = None


__all__ = [
    "SAMPLE_REQUESTS_FILENAME",
    "DEFAULT_CONTEXTS_DIR",
    "DEFAULT_GEMINI_MODEL",
    "GOAL_FILENAME",
    "POLICIES_FILENAME",
    "RESERVED_CONTEXT_STEMS",
    "REQUIRED_CONTEXT_SECTIONS",
    "natural_sort_key",
    "Stage1ContextError",
    "AgentInitializationError",
    "WorkspaceConflictError",
    "WorkspaceNotPopulatedError",
    "CaseNotFoundError",
    "LLMServiceError",
    "LLMConfigurationError",
    "LLMRateLimitError",
    "LLMTimeoutError",
    "LLMAPIError",
    "LLMResponseFormatError",
    "LLMOutputTruncatedError",
    "LLMSafetyBlockedError",
    "LLMUnexpectedFinishError",
    "ContextValidationError",
    "ContextFileExistsError",
    "AgentFoundation",
    "WorkspaceLoadResult",
    "ScopedDeliveryView",
    "ClassifiedAdLimit",
    "ClassifiedOutcomeReport",
    "ClassifiedSecondaryReport",
    "MissingEvidenceGap",
    "AbTestGroup",
    "CaseEvidenceBundle",
    "BriefSectionExcerpt",
    "ExtractedBriefContext",
    "LLMRequest",
    "LLMResponse",
    "ContextValidationResult",
    "ContextWriteResult",
    "Stage1RunResult",
]
