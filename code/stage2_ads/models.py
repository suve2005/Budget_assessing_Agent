"""Typed domain models, constants, and exceptions for Stage 2 Advertisement & Performance Analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from stage1_context.models import (
    AgentFoundation,
    Stage1RunResult,
    WorkspaceLoadResult,
)

STAGE2_HEADING: str = "Stage 2 — Advertisement and Performance Analysis"

REQUIRED_STAGE2_SUBSECTIONS: tuple[str, ...] = (
    "Advertisement Overview",
    "Historical Performance Findings",
    "Creative Analysis",
    "Video Analysis",
    "Creative Strengths and Weaknesses",
    "Relationship Between Creative and Performance",
    "Promising Advertisements",
    "Risks and Uncertainties",
    "Evidence References",
)

STAGE2_TOOL_NAMES: tuple[str, ...] = (
    "get_ad_creative_assets",
    "retrieve_creative_asset",
    "get_image_details",
    "get_video_metadata",
    "extract_video_frames",
    "extract_video_transcript",
    "get_video_audio",
    "get_video_segment_metrics",
    "get_ad_creative_summary",
    "grep",
)

DEFAULT_MAX_TOOL_ROUNDS: int = 8
DEFAULT_MAX_TOTAL_TOOL_CALLS: int = 24
DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS: int = 3

DEFAULT_STAGE2_MAX_OUTPUT_TOKENS: int = 8192
STAGE2_MAX_OUTPUT_TOKENS_ENV_VAR: str = "STAGE2_MAX_OUTPUT_TOKENS"

MAX_INLINE_MEDIA_BYTES: int = 10 * 1024 * 1024
DEFAULT_MAX_SESSION_INLINE_MEDIA_BYTES: int = 16 * 1024 * 1024
MAX_VIDEO_FRAMES: int = 6
DEFAULT_VIDEO_FRAMES: int = 4
DEFAULT_FRAME_MAX_WIDTH: int = 768
DEFAULT_FRAME_JPEG_QUALITY: int = 85


class Stage2AdsError(Exception):
    """Base exception for Stage 2 Advertisement and Performance Analysis errors."""


class Stage1ContextMissingError(Stage2AdsError):
    """Raised when the required Stage 1 case context file does not exist."""


class Stage1ContextInvalidError(Stage2AdsError):
    """Raised when an existing Stage 1 case context file fails structural validation."""


class Stage2ToolError(Stage2AdsError):
    """Raised internally by Stage 2 tool helpers for structured tool errors."""

    def __init__(self, message: str, *, error_type: str = "tool_error") -> None:
        super().__init__(message)
        self.error_type: str = error_type


class Stage2ToolLoopLimitError(Stage2AdsError):
    """Raised when the Stage 2 tool-calling loop exceeds round, call, or error limits."""


class Stage2ValidationError(Stage2AdsError):
    """Raised when generated Stage 2 Markdown fails structural, grounding, or policy checks."""

    def __init__(self, message: str, *, reasons: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.reasons: tuple[str, ...] = tuple(reasons)


class Stage2ContextWriteError(Stage2AdsError):
    """Raised when Stage 2 atomic append persistence or integrity verification fails."""


@dataclass(frozen=True)
class AssetFingerprint:
    """Verified on-disk file fingerprint and cross-ad byte-identity metadata for an active-case asset."""

    asset_id: str
    ad_id: str
    media_path: str
    media_type: str
    exists_on_disk: bool
    file_size_bytes: int | None
    sha256: str | None
    identical_to_asset_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolMediaAttachment:
    """Binary media attachment returned alongside a structured tool response."""

    data: bytes
    mime_type: str
    display_name: str


@dataclass(frozen=True)
class ToolExecutionResult:
    """Structured outcome of executing one Stage 2 read-only tool call."""

    tool_name: str
    status: Literal["ok", "error"]
    data: dict[str, Any]
    provenance: dict[str, Any]
    attachments: tuple[ToolMediaAttachment, ...] = ()
    error: dict[str, Any] | None = None
    assets_inspected: tuple[str, ...] = ()

    def to_response_dict(self) -> dict[str, Any]:
        """Serialize the JSON payload for Gemini FunctionResponse (excluding raw bytes)."""
        payload: dict[str, Any] = {
            "tool_name": self.tool_name,
            "status": self.status,
            "data": self.data,
            "provenance": self.provenance,
            "attachment_count": len(self.attachments),
            "attachments": [
                {
                    "display_name": att.display_name,
                    "mime_type": att.mime_type,
                    "byte_length": len(att.data),
                }
                for att in self.attachments
            ],
            "assets_inspected": list(self.assets_inspected),
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class ToolSpec:
    """Provider-agnostic tool declaration backed by a JSON Schema object."""

    name: str
    description: str
    parameters_json_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCallTraceEntry:
    """Audit record for a single tool invocation inside the Stage 2 tool loop."""

    round_index: int
    call_index: int
    call_id: str | None
    tool_name: str
    arguments: dict[str, Any]
    status: Literal["ok", "error"]
    error_type: str | None
    attachment_count: int
    attachment_mime_types: tuple[str, ...]
    assets_inspected: tuple[str, ...]
    assets_metadata_inspected: tuple[str, ...] = ()
    assets_visually_inspected: tuple[str, ...] = ()
    visual_inspection_mode: Literal[
        "none", "metadata_only", "pixels_attached", "pixels_deduplicated"
    ] = "none"
    deduplicated_attachment_count: int = 0
    omitted_attachment_count: int = 0


@dataclass(frozen=True)
class Stage2LLMRequest:
    """Provider-agnostic Stage 2 LLM request with structured tool declarations and loop bounds."""

    system_instruction: str
    user_prompt: str
    tool_specs: tuple[ToolSpec, ...]
    temperature: float = 0.0
    max_output_tokens: int | None = DEFAULT_STAGE2_MAX_OUTPUT_TOKENS
    timeout_seconds: float | None = None
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS
    max_total_tool_calls: int = DEFAULT_MAX_TOTAL_TOOL_CALLS
    max_consecutive_error_rounds: int = DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS
    max_session_inline_media_bytes: int = DEFAULT_MAX_SESSION_INLINE_MEDIA_BYTES


@dataclass(frozen=True)
class Stage2LLMResponse:
    """Aggregated outcome of a multi-round Stage 2 tool-calling LLM session."""

    text: str
    model_name: str
    provider_name: str
    rounds_completed: int
    tool_call_trace: tuple[ToolCallTraceEntry, ...]
    input_tokens: int | None = None
    output_tokens: int | None = None
    thoughts_tokens: int | None = None
    tool_use_prompt_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None


@dataclass(frozen=True)
class Stage2ValidationResult:
    """Validation outcome for generated Stage 2 analytical Markdown."""

    is_valid: bool
    cited_source_ids: tuple[str, ...]
    subsections_found: tuple[str, ...]


@dataclass(frozen=True)
class Stage2AppendResult:
    """Summary of an atomically persisted Stage 2 append to workspace/contexts/{case_id}.md."""

    case_id: str
    campaign_id: str
    output_path: Path
    already_present: bool
    replaced_existing_stage2: bool
    cited_source_ids: tuple[str, ...]
    generated_at: str
    stage1_sha256_before: str
    stage1_sha256_after: str


@dataclass(frozen=True)
class Stage2RunResult:
    """End-to-end execution result of Stage 2 Advertisement and Performance Analysis."""

    campaign_id: str
    case_id: str
    as_of: str
    context_append: Stage2AppendResult
    skipped_llm: bool
    model_name: str | None
    provider_name: str | None
    rounds_completed: int
    tool_call_trace: tuple[ToolCallTraceEntry, ...]
    assets_inspected: tuple[str, ...]
    input_tokens: int | None
    output_tokens: int | None
    thoughts_tokens: int | None
    tool_use_prompt_tokens: int | None
    total_tokens: int | None
    foundation: AgentFoundation | None = None
    assets_metadata_inspected: tuple[str, ...] = ()
    assets_visually_inspected: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProgressiveRunResult:
    """End-to-end execution result of the resume-safe Stage 0 -> Stage 1 -> Stage 2 pipeline."""

    campaign_id: str
    case_id: str
    as_of: str
    foundation: AgentFoundation
    workspace_load: WorkspaceLoadResult
    stage1_skipped: bool
    stage1_result: Stage1RunResult | None
    stage2_result: Stage2RunResult


__all__ = [
    "STAGE2_HEADING",
    "REQUIRED_STAGE2_SUBSECTIONS",
    "STAGE2_TOOL_NAMES",
    "DEFAULT_MAX_TOOL_ROUNDS",
    "DEFAULT_MAX_TOTAL_TOOL_CALLS",
    "DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS",
    "DEFAULT_STAGE2_MAX_OUTPUT_TOKENS",
    "STAGE2_MAX_OUTPUT_TOKENS_ENV_VAR",
    "MAX_INLINE_MEDIA_BYTES",
    "DEFAULT_MAX_SESSION_INLINE_MEDIA_BYTES",
    "MAX_VIDEO_FRAMES",
    "DEFAULT_VIDEO_FRAMES",
    "DEFAULT_FRAME_MAX_WIDTH",
    "DEFAULT_FRAME_JPEG_QUALITY",
    "Stage2AdsError",
    "Stage1ContextMissingError",
    "Stage1ContextInvalidError",
    "Stage2ToolError",
    "Stage2ToolLoopLimitError",
    "Stage2ValidationError",
    "Stage2ContextWriteError",
    "AssetFingerprint",
    "ToolMediaAttachment",
    "ToolExecutionResult",
    "ToolSpec",
    "ToolCallTraceEntry",
    "Stage2LLMRequest",
    "Stage2LLMResponse",
    "Stage2ValidationResult",
    "Stage2AppendResult",
    "Stage2RunResult",
    "ProgressiveRunResult",
]
