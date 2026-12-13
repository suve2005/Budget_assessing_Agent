"""Deterministic campaign data preparation layer and workspace SQLite schema."""

from __future__ import annotations

from .dataset_reader import (
    REQUIRED_REQUEST_CSV_HEADERS,
    SOURCE_SQLITE_DATABASES,
    DatasetReader,
)
from .models import (
    AbTestRecord,
    AdLimitRecord,
    AdMediaAsset,
    AdRecord,
    CampaignBrief,
    CampaignDataBundle,
    CampaignPrepError,
    CaseRequest,
    CaseScopeRecord,
    DatasetIntegrityError,
    DeliveryRecord,
    OutcomeReportRecord,
    SecondaryReportRecord,
    SupportingDataSource,
    UnknownCampaignError,
    VideoSegmentMetricRecord,
    WorkspaceSchemaError,
    WorkspaceSchemaReport,
)
from .workspace_schema import (
    DEFAULT_WORKSPACE_DB_PATH,
    EXPECTED_WORKSPACE_INDEXES,
    SCHEMA_VERSION,
    WORKSPACE_TABLE_ORDER,
    connect_workspace,
    initialize_empty_workspace,
    inspect_workspace_schema,
)

__all__ = [
    # Exceptions
    "CampaignPrepError",
    "UnknownCampaignError",
    "DatasetIntegrityError",
    "WorkspaceSchemaError",
    # Domain models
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
    # Workspace schema constants & API
    "SCHEMA_VERSION",
    "DEFAULT_WORKSPACE_DB_PATH",
    "WORKSPACE_TABLE_ORDER",
    "EXPECTED_WORKSPACE_INDEXES",
    "connect_workspace",
    "initialize_empty_workspace",
    "inspect_workspace_schema",
    # Dataset reader constants & API
    "REQUIRED_REQUEST_CSV_HEADERS",
    "SOURCE_SQLITE_DATABASES",
    "DatasetReader",
]
