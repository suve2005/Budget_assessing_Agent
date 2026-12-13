"""Typed immutable domain models and exceptions for campaign data preparation."""

from __future__ import annotations

from dataclasses import dataclass


class CampaignPrepError(Exception):
    """Base exception for deterministic campaign data preparation and workspace errors."""


class UnknownCampaignError(CampaignPrepError):
    """Raised when a requested campaign_id is not present in the request dataset."""


class DatasetIntegrityError(CampaignPrepError):
    """Raised when source dataset files violate structural or referential invariants."""


class WorkspaceSchemaError(CampaignPrepError):
    """Raised when the workspace SQLite database fails schema or integrity validation."""


@dataclass(frozen=True)
class CaseRequest:
    """Single scored or sample marketing request case from a requests CSV."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


@dataclass(frozen=True)
class CampaignBrief:
    """Parsed markdown brief associated with a campaign."""

    campaign_id: str
    brand_slug: str
    title: str
    brief_path: str
    brief_markdown: str
    about_section: str
    success_criteria_section: str
    budget_section: str


@dataclass(frozen=True)
class AdRecord:
    """Creative record belonging to a campaign or a referenced peer ad."""

    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_path: str | None
    ad_source: str
    brand: str | None


@dataclass(frozen=True)
class AdMediaAsset:
    """Individual media asset extracted from an ad's media_path field."""

    ad_id: str
    position: int
    media_path: str
    media_type: str
    file_ext: str


@dataclass(frozen=True)
class CaseScopeRecord:
    """Targeting scope row for either a direct case scope or a peer ad scope."""

    scope_id: str
    campaign_id: str
    case_id: str | None
    scope_type: str
    country: str | None
    region: str | None
    audience: str | None
    platform: str | None
    channel: str | None
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: int | None
    max_spend_usd: float | None


@dataclass(frozen=True)
class AdLimitRecord:
    """Spend or capacity constraint record tied to a scope and optionally an ad."""

    limit_id: str
    scope_id: str
    ad_id: str | None
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: str | None
    reported_on: str | None
    reason: str | None


@dataclass(frozen=True)
class DeliveryRecord:
    """Historical ad delivery report record."""

    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: str
    impressions: int | None
    clicks: int | None
    interactions: int | None
    video_starts: int | None
    spend_usd: float | None


@dataclass(frozen=True)
class OutcomeReportRecord:
    """Funnel or outcome event report tied to a delivery record."""

    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None
    reported_on: str
    settles_on: str | None
    measurement_definition: str | None


@dataclass(frozen=True)
class SecondaryReportRecord:
    """Secondary metric report (guardrail rate) tied to a delivery record."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int | None
    reported_on: str
    settles_on: str | None


@dataclass(frozen=True)
class AbTestRecord:
    """A/B test arm assignment and comparison metadata tied to a delivery record."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str | None
    changed_element: str | None
    held_fixed: str | None
    reported_on: str


@dataclass(frozen=True)
class VideoSegmentMetricRecord:
    """Retention and CTA click metrics for a video playback segment."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int | None
    playbacks_at_end: int | None
    cta_clicks: int | None
    reported_on: str


@dataclass(frozen=True)
class SupportingDataSource:
    """Provenance record describing an underlying dataset file or media asset."""

    source_key: str
    campaign_id: str
    source_type: str
    source_name: str
    relative_path: str
    exists_on_disk: bool
    record_count: int | None
    notes: str | None


@dataclass(frozen=True)
class CampaignDataBundle:
    """Complete deterministic in-memory data package prepared for a single campaign."""

    campaign_id: str
    request_dataset: str
    brief: CampaignBrief
    cases: tuple[CaseRequest, ...]
    ads: tuple[AdRecord, ...]
    ad_media_assets: tuple[AdMediaAsset, ...]
    case_scopes: tuple[CaseScopeRecord, ...]
    ad_limits: tuple[AdLimitRecord, ...]
    delivery_report: tuple[DeliveryRecord, ...]
    outcome_reports: tuple[OutcomeReportRecord, ...]
    secondary_reports: tuple[SecondaryReportRecord, ...]
    ab_tests: tuple[AbTestRecord, ...]
    video_segment_metrics: tuple[VideoSegmentMetricRecord, ...]
    supporting_data_sources: tuple[SupportingDataSource, ...]


@dataclass(frozen=True)
class WorkspaceSchemaReport:
    """Inspection summary of the Current Campaign Workspace SQLite database."""

    db_path: str
    schema_version: int
    foreign_keys_enabled: bool
    tables: tuple[str, ...]
    indexes: tuple[str, ...]
    row_counts: dict[str, int]
    foreign_key_violations: tuple[tuple[str, int, str, int], ...]
    is_empty: bool
    matches_expected_tables: bool


__all__ = [
    "CampaignPrepError",
    "UnknownCampaignError",
    "DatasetIntegrityError",
    "WorkspaceSchemaError",
    "CaseRequest",
    "CampaignBrief",
    "AdRecord",
    "AdMediaAsset",
    "CaseScopeRecord",
    "AdLimitRecord",
    "DeliveryRecord",
    "OutcomeReportRecord",
    "SecondaryReportRecord",
    "AbTestRecord",
    "VideoSegmentMetricRecord",
    "SupportingDataSource",
    "CampaignDataBundle",
    "WorkspaceSchemaReport",
]
