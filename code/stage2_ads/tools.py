"""Read-only, scope-isolated, as_of-enforced Stage 2 creative and evidence tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from campaign_prep.models import AdMediaAsset, AdRecord, VideoSegmentMetricRecord
from stage1_context.models import (
    CaseEvidenceBundle,
    ExtractedBriefContext,
    ScopedDeliveryView,
    natural_sort_key,
)

from .media_utils import (
    build_active_asset_fingerprints,
    compute_file_sha256,
    extract_video_frames_jpeg,
    guess_mime_type,
    inspect_image_file,
    inspect_video_file,
    parse_mp4_boxes,
    parse_sidecar_subtitles,
    resolve_safe_media_path,
)
from .models import (
    DEFAULT_FRAME_MAX_WIDTH,
    DEFAULT_VIDEO_FRAMES,
    MAX_INLINE_MEDIA_BYTES,
    MAX_VIDEO_FRAMES,
    STAGE2_TOOL_NAMES,
    AssetFingerprint,
    Stage2ToolError,
    ToolExecutionResult,
    ToolMediaAttachment,
    ToolSpec,
)

GREP_SCOPES: tuple[str, ...] = (
    "all",
    "case_request",
    "campaign_brief",
    "ads",
    "ad_limits",
    "outcome_reports",
    "ab_tests",
    "stage1_context",
)
_MAX_GREP_QUERY_LEN: int = 200
_MIN_FRAME_MAX_WIDTH: int = 128
_MAX_FRAME_MAX_WIDTH: int = 1920
_MAX_GREP_MATCHES: int = 100
_DEFAULT_GREP_MATCHES: int = 25
_GREP_EXCERPT_WINDOW: int = 160


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _canonical_asset_id(asset: AdMediaAsset) -> str:
    return f"{asset.ad_id}:asset_{asset.position}"


@dataclass(frozen=True)
class _CorpusDoc:
    scope: str
    source_id: str
    lines: tuple[str, ...]


class Stage2ToolContext:
    """In-memory active-case index (strictly <= as_of) backing all Stage 2 read-only tools."""

    def __init__(
        self,
        evidence: CaseEvidenceBundle,
        brief_context: ExtractedBriefContext,
        stage1_context_markdown: str,
        dataset_dir: Path | str = Path("dataset"),
    ) -> None:
        self.evidence: CaseEvidenceBundle = evidence
        self.brief_context: ExtractedBriefContext = brief_context
        self.stage1_context_markdown: str = stage1_context_markdown
        self.dataset_dir: Path = Path(dataset_dir)

        all_ads: tuple[AdRecord, ...] = tuple(
            sorted(
                (*evidence.campaign_ads, *evidence.peer_ads),
                key=lambda a: natural_sort_key(a.ad_id),
            )
        )
        self.ads_by_id: dict[str, AdRecord] = {ad.ad_id: ad for ad in all_ads}
        self.peer_ad_ids: frozenset[str] = frozenset(a.ad_id for a in evidence.peer_ads)

        sorted_assets = sorted(
            evidence.ad_media_assets,
            key=lambda m: (natural_sort_key(m.ad_id), m.position),
        )
        self.assets_by_id: dict[str, AdMediaAsset] = {}
        assets_by_ad_tmp: dict[str, list[AdMediaAsset]] = {}
        asset_ids_by_path_tmp: dict[str, list[str]] = {}
        for asset in sorted_assets:
            aid = _canonical_asset_id(asset)
            self.assets_by_id[aid] = asset
            assets_by_ad_tmp.setdefault(asset.ad_id, []).append(asset)
            asset_ids_by_path_tmp.setdefault(asset.media_path, []).append(aid)

        self.assets_by_ad_id: dict[str, tuple[AdMediaAsset, ...]] = {
            ad_id: tuple(items) for ad_id, items in assets_by_ad_tmp.items()
        }
        self.asset_ids_by_media_path: dict[str, tuple[str, ...]] = {
            mpath: tuple(aids) for mpath, aids in asset_ids_by_path_tmp.items()
        }
        self.asset_fingerprints: dict[str, AssetFingerprint]
        self.identical_asset_groups: tuple[tuple[str, tuple[str, ...]], ...]
        self.asset_fingerprints, self.identical_asset_groups = (
            build_active_asset_fingerprints(sorted_assets, self.dataset_dir)
        )

        all_deliveries = (*evidence.direct_deliveries, *evidence.peer_deliveries)
        self.deliveries_by_id: dict[str, ScopedDeliveryView] = {
            view.delivery.delivery_id: view for view in all_deliveries
        }
        deliveries_by_ad_tmp: dict[str, list[ScopedDeliveryView]] = {}
        for view in all_deliveries:
            deliveries_by_ad_tmp.setdefault(view.delivery.ad_id, []).append(view)
        self.deliveries_by_ad_id: dict[str, tuple[ScopedDeliveryView, ...]] = {
            ad_id: tuple(
                sorted(views, key=lambda v: natural_sort_key(v.delivery.delivery_id))
            )
            for ad_id, views in deliveries_by_ad_tmp.items()
        }

        as_of = evidence.case.as_of
        self.direct_segment_ids: frozenset[str] = frozenset(
            seg.segment_report_id
            for seg in evidence.direct_video_segments
            if seg.reported_on <= as_of
        )
        all_segments = [
            seg
            for seg in (*evidence.direct_video_segments, *evidence.peer_video_segments)
            if seg.reported_on <= as_of and seg.delivery_id in self.deliveries_by_id
        ]
        all_segments.sort(
            key=lambda s: (
                natural_sort_key(s.delivery_id),
                s.segment_start_ms,
                natural_sort_key(s.segment_report_id),
            )
        )
        segs_by_delivery_tmp: dict[str, list[VideoSegmentMetricRecord]] = {}
        segs_by_ad_tmp: dict[str, list[VideoSegmentMetricRecord]] = {}
        for seg in all_segments:
            segs_by_delivery_tmp.setdefault(seg.delivery_id, []).append(seg)
            ad_id = self.deliveries_by_id[seg.delivery_id].delivery.ad_id
            segs_by_ad_tmp.setdefault(ad_id, []).append(seg)

        self.segments_by_delivery_id: dict[str, tuple[VideoSegmentMetricRecord, ...]] = {
            did: tuple(segs) for did, segs in segs_by_delivery_tmp.items()
        }
        self.segments_by_ad_id: dict[str, tuple[VideoSegmentMetricRecord, ...]] = {
            ad_id: tuple(segs) for ad_id, segs in segs_by_ad_tmp.items()
        }

        self._corpus_docs: tuple[_CorpusDoc, ...] = self._build_grep_corpus()

    def _build_grep_corpus(self) -> tuple[_CorpusDoc, ...]:
        ev = self.evidence
        case = ev.case
        docs: list[_CorpusDoc] = []

        # case_request
        case_lines = (
            f"case_id={case.case_id} campaign_id={case.campaign_id} as_of={case.as_of} "
            f"decision_deadline={case.decision_deadline} budget_usd={case.budget_usd}",
            f"objective={case.objective} success_event={case.success_event} "
            f"outcome_value_usd={case.outcome_value_usd} incentive_cost_usd={case.incentive_cost_usd}",
            f"secondary_metric={case.secondary_metric} {case.secondary_operator} {case.secondary_limit_pct}%",
            f"question: {case.question}",
        )
        docs.append(_CorpusDoc(scope="case_request", source_id=case.case_id, lines=case_lines))

        # campaign_brief
        brief_lines: list[str] = [
            f"campaign_title={self.brief_context.title} brand_slug={self.brief_context.brand_slug} "
            f"brief_path={self.brief_context.brief_path}"
        ]
        for excerpt in self.brief_context.relevant_sections:
            brief_lines.append(f"## {excerpt.heading}")
            brief_lines.extend(excerpt.content.splitlines())
        for omitted in self.brief_context.omitted_items:
            brief_lines.append(f"omitted: {omitted}")
        docs.append(
            _CorpusDoc(
                scope="campaign_brief",
                source_id=self.brief_context.brief_path,
                lines=tuple(brief_lines),
            )
        )

        # ads
        for ad in (*ev.campaign_ads, *ev.peer_ads):
            ad_assets = self.assets_by_ad_id.get(ad.ad_id, ())
            asset_summary = ", ".join(
                f"{_canonical_asset_id(a)}({a.media_type}:{a.media_path})" for a in ad_assets
            ) or "none"
            lines = (
                f"ad_id={ad.ad_id} ad_source={ad.ad_source} brand={ad.brand} cta={ad.cta} media_path={ad.media_path}",
                f"ad_copy={ad.ad_copy}",
                f"assets={asset_summary}",
            )
            docs.append(_CorpusDoc(scope="ads", source_id=ad.ad_id, lines=lines))

        # ad_limits
        for lim in (*ev.direct_ad_limits, *ev.peer_ad_limits):
            r = lim.record
            docs.append(
                _CorpusDoc(
                    scope="ad_limits",
                    source_id=r.limit_id,
                    lines=(
                        f"limit_id={r.limit_id} scope_id={r.scope_id} ad_id={r.ad_id} "
                        f"applies_to={lim.applies_to} temporal_status={lim.temporal_status} "
                        f"max_spend_usd={r.max_spend_usd} remaining_capacity={r.remaining_capacity} "
                        f"reported_on={r.reported_on} effective_on={r.effective_on} reason={r.reason}",
                    ),
                )
            )

        # outcome_reports (outcome/funnel + secondary metric reports visible <= as_of)
        for rep in (*ev.direct_outcome_reports, *ev.peer_outcome_reports):
            r = rep.record
            docs.append(
                _CorpusDoc(
                    scope="outcome_reports",
                    source_id=r.report_id,
                    lines=(
                        f"report_id={r.report_id} delivery_id={r.delivery_id} stage={r.stage} "
                        f"event={r.event} status={rep.status} count={r.count} "
                        f"reported_on={r.reported_on} settles_on={r.settles_on} "
                        f"measurement_definition={r.measurement_definition}",
                    ),
                )
            )
        for rep in (*ev.direct_secondary_reports, *ev.peer_secondary_reports):
            r = rep.record
            docs.append(
                _CorpusDoc(
                    scope="outcome_reports",
                    source_id=r.report_id,
                    lines=(
                        f"secondary_report_id={r.report_id} delivery_id={r.delivery_id} "
                        f"metric={r.metric} status={rep.status} numerator={r.numerator} "
                        f"denominator={r.denominator} rate_pct={rep.rate_pct} "
                        f"meets_limit={rep.meets_limit} window_days={r.window_days} "
                        f"reported_on={r.reported_on} settles_on={r.settles_on}",
                    ),
                )
            )

        # ab_tests
        for grp in (*ev.direct_ab_tests, *ev.peer_ab_tests):
            arm_lines = [
                f"comparison_id={grp.comparison_id} reported_on={grp.reported_on} "
                f"distinct_arms={grp.distinct_arm_count} complete={grp.is_multi_arm_complete} "
                f"assignment_method={grp.assignment_method} changed_element={grp.changed_element} "
                f"held_fixed={grp.held_fixed}"
            ]
            for arm in grp.arms:
                arm_lines.append(
                    f"arm_id={arm.arm_id} delivery_id={arm.delivery_id} "
                    f"changed_element={arm.changed_element} held_fixed={arm.held_fixed}"
                )
            docs.append(
                _CorpusDoc(
                    scope="ab_tests",
                    source_id=grp.comparison_id,
                    lines=tuple(arm_lines),
                )
            )

        # stage1_context
        if self.stage1_context_markdown:
            docs.append(
                _CorpusDoc(
                    scope="stage1_context",
                    source_id=f"{case.case_id}.md:stage1",
                    lines=tuple(self.stage1_context_markdown.splitlines()),
                )
            )

        return tuple(docs)

    @property
    def corpus_docs(self) -> tuple[_CorpusDoc, ...]:
        return self._corpus_docs


def _build_tool_specs() -> tuple[ToolSpec, ...]:
    asset_locator_props: dict[str, Any] = {
        "asset_id": {
            "type": "string",
            "description": "Canonical active-case asset identifier (e.g., 'ad_01:asset_0').",
        },
        "media_path": {
            "type": "string",
            "description": "Dataset-relative media path belonging to an active-case asset.",
        },
    }

    specs = (
        ToolSpec(
            name="get_ad_creative_assets",
            description=(
                "List registered media assets and catalog metadata for an active-case "
                "advertisement (returns asset_count=0 for text-only ads). Each asset includes "
                "verified `sha256` and `identical_to_asset_ids` so byte-identical assets shared "
                "across ads only need pixel inspection once."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "ad_id": {
                        "type": "string",
                        "description": "Active-case advertisement ID (e.g., 'ad_01').",
                    },
                },
                "required": ["ad_id"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="retrieve_creative_asset",
            description=(
                "Primary tool for direct visual/multimodal pixel inspection of active-case "
                "image assets. Retrieves file metadata (including verified `sha256` and "
                "`identical_to_asset_ids`) and attaches raw image bytes inline by default "
                "(`include_media_bytes=true` for images). Videos and other non-image assets "
                "default to metadata-only unless `include_media_bytes=true` is explicitly passed."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **asset_locator_props,
                    "include_media_bytes": {
                        "type": "boolean",
                        "description": (
                            "Attach raw asset bytes inline when <= 10 MiB "
                            "(default: true for images; false/metadata-only for videos and other "
                            "non-image assets — pass true explicitly to attach video bytes, or use "
                            "extract_video_frames / get_video_audio)."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="get_image_details",
            description=(
                "Inspect an active-case image asset read-only for technical metadata (width, "
                "height, aspect ratio, orientation, format, color mode, file size, animation, "
                "EXIF orientation, verified `sha256`, and `identical_to_asset_ids`) and "
                "optionally attach the image bytes. WARNING: default `include_image_bytes=false` "
                "returns technical metadata ONLY (zero pixels attached) and CANNOT support "
                "visual content descriptions; pass `include_image_bytes=true` or call "
                "`retrieve_creative_asset` for pixel inspection."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **asset_locator_props,
                    "include_image_bytes": {
                        "type": "boolean",
                        "description": (
                            "Attach image bytes inline for visual inspection (default: false — "
                            "returns technical metadata ONLY with zero pixels attached; set true "
                            "or call retrieve_creative_asset to inspect visual content)."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="get_video_metadata",
            description=(
                "Inspect an active-case video asset read-only (resolution, orientation, fps, "
                "frame count, duration, video/audio codecs, audio track presence, subtitle track presence)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **asset_locator_props,
                },
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="extract_video_frames",
            description=(
                "Sample key frames from an active-case video asset in memory as JPEG images "
                "(either at specific timestamps_ms or evenly sampled across the video)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **asset_locator_props,
                    "timestamps_ms": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "minItems": 1,
                        "maxItems": MAX_VIDEO_FRAMES,
                        "description": (
                            f"Specific timestamps in milliseconds to sample (1 to {MAX_VIDEO_FRAMES} items)."
                        ),
                    },
                    "num_frames": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_VIDEO_FRAMES,
                        "description": (
                            f"Number of evenly spaced frames when timestamps_ms is omitted "
                            f"(1 to {MAX_VIDEO_FRAMES}, default: {DEFAULT_VIDEO_FRAMES})."
                        ),
                    },
                    "max_width": {
                        "type": "integer",
                        "minimum": _MIN_FRAME_MAX_WIDTH,
                        "maximum": _MAX_FRAME_MAX_WIDTH,
                        "description": (
                            f"Maximum frame width in pixels ({_MIN_FRAME_MAX_WIDTH} to "
                            f"{_MAX_FRAME_MAX_WIDTH}, default: {DEFAULT_FRAME_MAX_WIDTH})."
                        ),
                    },
                    "include_frame_bytes": {
                        "type": "boolean",
                        "description": "Attach extracted JPEG frames inline (default: true).",
                    },
                },
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="extract_video_transcript",
            description=(
                "Check for sidecar (.vtt/.srt) subtitles or embedded subtitle tracks for an "
                "active-case video asset. Reports honest unavailability when no transcript exists."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **asset_locator_props,
                },
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="get_video_audio",
            description=(
                "Inspect audio track metadata in an active-case video asset and optionally "
                "attach the MP4 container with audio when separate audio extraction is unavailable."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **asset_locator_props,
                    "include_media_bytes": {
                        "type": "boolean",
                        "description": (
                            "Attach the MP4 container bytes when an audio track is present and "
                            "within inline size limits (default: false)."
                        ),
                    },
                },
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="get_video_segment_metrics",
            description=(
                "Retrieve as_of-filtered video playback retention, drop-off, and CTA click "
                "segment metrics for an active-case ad_id and/or delivery_id."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "ad_id": {
                        "type": "string",
                        "description": "Active-case advertisement ID.",
                    },
                    "delivery_id": {
                        "type": "string",
                        "description": "Active-case historical delivery ID.",
                    },
                },
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="get_ad_creative_summary",
            description=(
                "Check for any precomputed creative summary for an active-case ad_id and "
                "return verified catalog metadata from ads and ad_media_assets."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "ad_id": {
                        "type": "string",
                        "description": "Active-case advertisement ID.",
                    },
                },
                "required": ["ad_id"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="grep",
            description=(
                "Perform a literal substring search (non-regex) over active-case evidence "
                "available on or before as_of and the Stage 1 context."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": _MAX_GREP_QUERY_LEN,
                        "description": f"Literal substring to search (1..{_MAX_GREP_QUERY_LEN} chars).",
                    },
                    "scope": {
                        "type": "string",
                        "enum": list(GREP_SCOPES),
                        "description": "Text corpus scope to search (default: 'all').",
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Whether substring matching is case-sensitive (default: true).",
                    },
                    "max_matches": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_GREP_MATCHES,
                        "description": (
                            f"Maximum matches to return (1..{_MAX_GREP_MATCHES}, "
                            f"default: {_DEFAULT_GREP_MATCHES})."
                        ),
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
    )

    assert tuple(spec.name for spec in specs) == STAGE2_TOOL_NAMES
    return specs


_TOOL_SPECS: tuple[ToolSpec, ...] = _build_tool_specs()


class Stage2ToolRegistry:
    """Validates and executes all 10 read-only Stage 2 tools against Stage2ToolContext."""

    def __init__(self, context: Stage2ToolContext) -> None:
        self.context: Stage2ToolContext = context
        self._handlers = {
            "get_ad_creative_assets": self._tool_get_ad_creative_assets,
            "retrieve_creative_asset": self._tool_retrieve_creative_asset,
            "get_image_details": self._tool_get_image_details,
            "get_video_metadata": self._tool_get_video_metadata,
            "extract_video_frames": self._tool_extract_video_frames,
            "extract_video_transcript": self._tool_extract_video_transcript,
            "get_video_audio": self._tool_get_video_audio,
            "get_video_segment_metrics": self._tool_get_video_segment_metrics,
            "get_ad_creative_summary": self._tool_get_ad_creative_summary,
            "grep": self._tool_grep,
        }

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        """Return immutable specifications for all 10 Stage 2 tools."""
        return _TOOL_SPECS

    def execute(self, tool_name: str, raw_arguments: Any) -> ToolExecutionResult:
        """Validate arguments and execute a named tool, returning a structured result."""
        base_prov = {
            "case_id": self.context.evidence.case.case_id,
            "as_of": self.context.evidence.case.as_of,
        }

        if not isinstance(tool_name, str) or tool_name not in self._handlers:
            return self._error_result(
                tool_name=str(tool_name),
                error_type="unknown_tool",
                message=(
                    f"Unknown tool {tool_name!r}. Allowed tools: {list(STAGE2_TOOL_NAMES)}."
                ),
                provenance=base_prov,
            )

        if raw_arguments is None:
            args: dict[str, Any] = {}
        elif isinstance(raw_arguments, dict):
            args = dict(raw_arguments)
        else:
            return self._error_result(
                tool_name=tool_name,
                error_type="invalid_arguments",
                message=(
                    f"Tool '{tool_name}' arguments must be a JSON object/dict, "
                    f"got {type(raw_arguments).__name__}."
                ),
                provenance=base_prov,
            )

        try:
            return self._handlers[tool_name](args)
        except Stage2ToolError as exc:
            return self._error_result(
                tool_name=tool_name,
                error_type=exc.error_type,
                message=str(exc),
                provenance=base_prov,
            )
        except Exception as exc:
            return self._error_result(
                tool_name=tool_name,
                error_type="internal_tool_error",
                message=f"Unexpected error executing '{tool_name}': {exc}",
                provenance=base_prov,
            )

    @staticmethod
    def _error_result(
        *,
        tool_name: str,
        error_type: str,
        message: str,
        provenance: dict[str, Any],
    ) -> ToolExecutionResult:
        return ToolExecutionResult(
            tool_name=tool_name,
            status="error",
            data={},
            provenance=provenance,
            attachments=(),
            error={"error_type": error_type, "message": message},
            assets_inspected=(),
        )

    @staticmethod
    def _reject_unknown_keys(
        tool_name: str,
        args: dict[str, Any],
        allowed: frozenset[str],
    ) -> None:
        extra = sorted(set(args.keys()) - allowed)
        if extra:
            raise Stage2ToolError(
                f"Tool '{tool_name}' received unexpected parameter(s): {extra}.",
                error_type="invalid_arguments",
            )

    @staticmethod
    def _require_nonempty_str(args: dict[str, Any], key: str) -> str:
        val = args.get(key)
        if not isinstance(val, str) or not val.strip():
            raise Stage2ToolError(
                f"Parameter '{key}' must be a non-empty string.",
                error_type="invalid_arguments",
            )
        return val.strip()

    @staticmethod
    def _optional_nonempty_str(args: dict[str, Any], key: str) -> str | None:
        if key not in args or args[key] is None:
            return None
        val = args[key]
        if not isinstance(val, str) or not val.strip():
            raise Stage2ToolError(
                f"Parameter '{key}' must be a non-empty string when provided.",
                error_type="invalid_arguments",
            )
        return val.strip()

    @staticmethod
    def _optional_bool(args: dict[str, Any], key: str, default: bool) -> bool:
        if key not in args or args[key] is None:
            return default
        val = args[key]
        if not _is_strict_bool(val):
            raise Stage2ToolError(
                f"Parameter '{key}' must be a boolean.",
                error_type="invalid_arguments",
            )
        return val

    @staticmethod
    def _optional_int_in_range(
        args: dict[str, Any],
        key: str,
        *,
        default: int,
        minimum: int,
        maximum: int,
    ) -> int:
        if key not in args or args[key] is None:
            return default
        val = args[key]
        if not _is_strict_int(val):
            raise Stage2ToolError(
                f"Parameter '{key}' must be an integer.",
                error_type="invalid_arguments",
            )
        if val < minimum or val > maximum:
            raise Stage2ToolError(
                f"Parameter '{key}' must be between {minimum} and {maximum}, got {val}.",
                error_type="invalid_arguments",
            )
        return val

    def _resolve_active_asset(
        self,
        args: dict[str, Any],
    ) -> tuple[str, AdMediaAsset, Path]:
        asset_id = self._optional_nonempty_str(args, "asset_id")
        media_path = self._optional_nonempty_str(args, "media_path")

        if asset_id is None and media_path is None:
            raise Stage2ToolError(
                "Either 'asset_id' or 'media_path' must be provided.",
                error_type="invalid_arguments",
            )

        # Always enforce traversal check on caller-supplied media_path before lookup.
        if media_path is not None:
            resolve_safe_media_path(self.context.dataset_dir, media_path)

        if asset_id is not None:
            asset = self.context.assets_by_id.get(asset_id)
            if asset is None:
                raise Stage2ToolError(
                    f"Asset '{asset_id}' was not found in the active case.",
                    error_type="not_found_in_active_case",
                )
            if media_path is not None and asset.media_path != media_path:
                raise Stage2ToolError(
                    f"Asset '{asset_id}' has media_path '{asset.media_path}', "
                    f"which does not match requested media_path '{media_path}'.",
                    error_type="invalid_arguments",
                )
            resolved_path = resolve_safe_media_path(self.context.dataset_dir, asset.media_path)
            return asset_id, asset, resolved_path

        assert media_path is not None
        matching_ids = self.context.asset_ids_by_media_path.get(media_path)
        if not matching_ids:
            raise Stage2ToolError(
                f"Media path '{media_path}' was not found in the active case.",
                error_type="not_found_in_active_case",
            )
        resolved_asset_id = matching_ids[0]
        asset = self.context.assets_by_id[resolved_asset_id]
        resolved_path = resolve_safe_media_path(self.context.dataset_dir, asset.media_path)
        return resolved_asset_id, asset, resolved_path

    def _base_asset_provenance(self, asset_id: str, asset: AdMediaAsset) -> dict[str, Any]:
        return {
            "case_id": self.context.evidence.case.case_id,
            "as_of": self.context.evidence.case.as_of,
            "source_ids": [asset.ad_id],
            "ad_id": asset.ad_id,
            "asset_id": asset_id,
            "media_path": asset.media_path,
            "is_peer_quarantined": asset.ad_id in self.context.peer_ad_ids,
        }

    # --- Tool 1: get_ad_creative_assets ---
    def _tool_get_ad_creative_assets(self, args: dict[str, Any]) -> ToolExecutionResult:
        self._reject_unknown_keys("get_ad_creative_assets", args, frozenset({"ad_id"}))
        ad_id = self._require_nonempty_str(args, "ad_id")

        ad = self.context.ads_by_id.get(ad_id)
        if ad is None:
            raise Stage2ToolError(
                f"Advertisement '{ad_id}' was not found in the active case.",
                error_type="not_found_in_active_case",
            )

        assets_payload: list[dict[str, Any]] = []
        for asset in self.context.assets_by_ad_id.get(ad_id, ()):
            aid = _canonical_asset_id(asset)
            mime_type = guess_mime_type(asset.file_ext, asset.media_type)
            exists_on_disk = False
            file_size_bytes: int | None = None
            try:
                resolved = resolve_safe_media_path(self.context.dataset_dir, asset.media_path)
                if resolved.is_file():
                    exists_on_disk = True
                    file_size_bytes = resolved.stat().st_size
            except Stage2ToolError:
                exists_on_disk = False
            fp = self.context.asset_fingerprints.get(aid)
            sha256_val = fp.sha256 if fp is not None else None
            if sha256_val is None and exists_on_disk:
                try:
                    sha256_val = compute_file_sha256(resolved)
                except Stage2ToolError:
                    sha256_val = None
            identical_ids = list(fp.identical_to_asset_ids) if fp is not None else []
            assets_payload.append(
                {
                    "asset_id": aid,
                    "ad_id": asset.ad_id,
                    "position": asset.position,
                    "media_path": asset.media_path,
                    "media_type": asset.media_type,
                    "file_ext": asset.file_ext,
                    "mime_type": mime_type,
                    "exists_on_disk": exists_on_disk,
                    "file_size_bytes": file_size_bytes,
                    "sha256": sha256_val,
                    "identical_to_asset_ids": identical_ids,
                }
            )

        return ToolExecutionResult(
            tool_name="get_ad_creative_assets",
            status="ok",
            data={
                "ad_id": ad.ad_id,
                "ad_source": ad.ad_source,
                "is_peer_quarantined": ad.ad_id in self.context.peer_ad_ids,
                "brand": ad.brand,
                "cta": ad.cta,
                "ad_copy": ad.ad_copy,
                "asset_count": len(assets_payload),
                "assets": assets_payload,
            },
            provenance={
                "case_id": self.context.evidence.case.case_id,
                "as_of": self.context.evidence.case.as_of,
                "source_ids": [ad.ad_id],
                "table": "ads+ad_media_assets",
            },
        )

    # --- Tool 2: retrieve_creative_asset ---
    def _tool_retrieve_creative_asset(self, args: dict[str, Any]) -> ToolExecutionResult:
        self._reject_unknown_keys(
            "retrieve_creative_asset",
            args,
            frozenset({"asset_id", "media_path", "include_media_bytes"}),
        )
        raw_include_bytes = args.get("include_media_bytes")
        if raw_include_bytes is not None and not _is_strict_bool(raw_include_bytes):
            raise Stage2ToolError(
                "Parameter 'include_media_bytes' must be a boolean.",
                error_type="invalid_arguments",
            )
        asset_id, asset, resolved_path = self._resolve_active_asset(args)

        if not resolved_path.is_file():
            raise Stage2ToolError(
                f"Creative asset file does not exist on disk: {asset.media_path}",
                error_type="file_not_found",
            )

        include_bytes_omitted = raw_include_bytes is None
        include_bytes = (
            (asset.media_type == "image")
            if include_bytes_omitted
            else raw_include_bytes
        )

        file_size = resolved_path.stat().st_size
        mime_type = guess_mime_type(asset.file_ext, asset.media_type)
        attachments: tuple[ToolMediaAttachment, ...] = ()
        media_bytes_attached = False
        delivery_mode = "metadata_only"
        warning: str | None = None
        note: str | None = None

        if include_bytes:
            if file_size <= MAX_INLINE_MEDIA_BYTES:
                raw_bytes = resolved_path.read_bytes()
                display_name = f"{asset_id.replace(':', '_')}{asset.file_ext}"
                attachments = (
                    ToolMediaAttachment(
                        data=raw_bytes,
                        mime_type=mime_type,
                        display_name=display_name,
                    ),
                )
                media_bytes_attached = True
                delivery_mode = "inline_bytes"
            else:
                warning = (
                    f"Asset size ({file_size} bytes) exceeds inline attachment limit "
                    f"({MAX_INLINE_MEDIA_BYTES} bytes); returned metadata only."
                )
        elif include_bytes_omitted and asset.media_type != "image":
            if asset.media_type == "video":
                note = (
                    "Videos default to metadata-only retrieval to conserve session inline media "
                    "budget. Pass include_media_bytes=true to attach the raw video bytes inline "
                    "(subject to per-asset and session size limits), or use extract_video_frames "
                    "or get_video_audio for targeted inspection."
                )
            else:
                note = (
                    f"Assets of media_type='{asset.media_type}' default to metadata-only retrieval. "
                    "Pass include_media_bytes=true to attach the raw bytes inline (subject to "
                    "per-asset and session size limits)."
                )

        fp = self.context.asset_fingerprints.get(asset_id)
        sha256_val = (
            fp.sha256
            if fp is not None and fp.sha256 is not None
            else compute_file_sha256(resolved_path)
        )
        identical_ids = list(fp.identical_to_asset_ids) if fp is not None else []

        data: dict[str, Any] = {
            "asset_id": asset_id,
            "ad_id": asset.ad_id,
            "is_peer_quarantined": asset.ad_id in self.context.peer_ad_ids,
            "media_path": asset.media_path,
            "media_type": asset.media_type,
            "file_ext": asset.file_ext,
            "mime_type": mime_type,
            "file_size_bytes": file_size,
            "sha256": sha256_val,
            "identical_to_asset_ids": identical_ids,
            "media_bytes_attached": media_bytes_attached,
            "attached_inline": media_bytes_attached,
            "delivery_mode": delivery_mode,
        }
        if warning is not None:
            data["warning"] = warning
        if note is not None:
            data["note"] = note

        return ToolExecutionResult(
            tool_name="retrieve_creative_asset",
            status="ok",
            data=data,
            provenance=self._base_asset_provenance(asset_id, asset),
            attachments=attachments,
            assets_inspected=(asset_id,),
        )

    # --- Tool 3: get_image_details ---
    def _tool_get_image_details(self, args: dict[str, Any]) -> ToolExecutionResult:
        self._reject_unknown_keys(
            "get_image_details",
            args,
            frozenset({"asset_id", "media_path", "include_image_bytes"}),
        )
        include_bytes = self._optional_bool(args, "include_image_bytes", default=False)
        asset_id, asset, resolved_path = self._resolve_active_asset(args)

        if asset.media_type != "image":
            raise Stage2ToolError(
                f"Asset '{asset_id}' has media_type='{asset.media_type}', not 'image'.",
                error_type="unsupported_media_type",
            )

        details = inspect_image_file(resolved_path)
        mime_type = guess_mime_type(asset.file_ext, asset.media_type)
        attachments: tuple[ToolMediaAttachment, ...] = ()
        image_bytes_attached = False
        warning: str | None = None

        if include_bytes:
            file_size = details["file_size_bytes"]
            if file_size <= MAX_INLINE_MEDIA_BYTES:
                raw_bytes = resolved_path.read_bytes()
                display_name = f"{asset_id.replace(':', '_')}{asset.file_ext}"
                attachments = (
                    ToolMediaAttachment(
                        data=raw_bytes,
                        mime_type=mime_type,
                        display_name=display_name,
                    ),
                )
                image_bytes_attached = True
            else:
                warning = (
                    f"Image size ({file_size} bytes) exceeds inline attachment limit "
                    f"({MAX_INLINE_MEDIA_BYTES} bytes); returned metadata only."
                )

        fp = self.context.asset_fingerprints.get(asset_id)
        sha256_val = (
            fp.sha256
            if fp is not None and fp.sha256 is not None
            else compute_file_sha256(resolved_path)
        )
        identical_ids = list(fp.identical_to_asset_ids) if fp is not None else []

        data: dict[str, Any] = {
            "asset_id": asset_id,
            "ad_id": asset.ad_id,
            "is_peer_quarantined": asset.ad_id in self.context.peer_ad_ids,
            "media_path": asset.media_path,
            "mime_type": mime_type,
            **details,
            "sha256": sha256_val,
            "identical_to_asset_ids": identical_ids,
            "image_bytes_attached": image_bytes_attached,
        }
        if warning is not None:
            data["warning"] = warning

        return ToolExecutionResult(
            tool_name="get_image_details",
            status="ok",
            data=data,
            provenance=self._base_asset_provenance(asset_id, asset),
            attachments=attachments,
            assets_inspected=(asset_id,),
        )

    # --- Tool 4: get_video_metadata ---
    def _tool_get_video_metadata(self, args: dict[str, Any]) -> ToolExecutionResult:
        self._reject_unknown_keys(
            "get_video_metadata",
            args,
            frozenset({"asset_id", "media_path"}),
        )
        asset_id, asset, resolved_path = self._resolve_active_asset(args)

        if asset.media_type != "video":
            raise Stage2ToolError(
                f"Asset '{asset_id}' has media_type='{asset.media_type}', not 'video'.",
                error_type="unsupported_media_type",
            )

        meta = inspect_video_file(resolved_path)
        return ToolExecutionResult(
            tool_name="get_video_metadata",
            status="ok",
            data={
                "asset_id": asset_id,
                "ad_id": asset.ad_id,
                "is_peer_quarantined": asset.ad_id in self.context.peer_ad_ids,
                "media_path": asset.media_path,
                "mime_type": guess_mime_type(asset.file_ext, asset.media_type),
                **meta,
            },
            provenance=self._base_asset_provenance(asset_id, asset),
            assets_inspected=(asset_id,),
        )

    # --- Tool 5: extract_video_frames ---
    def _tool_extract_video_frames(self, args: dict[str, Any]) -> ToolExecutionResult:
        self._reject_unknown_keys(
            "extract_video_frames",
            args,
            frozenset(
                {
                    "asset_id",
                    "media_path",
                    "timestamps_ms",
                    "num_frames",
                    "max_width",
                    "include_frame_bytes",
                }
            ),
        )
        raw_timestamps = args.get("timestamps_ms")
        timestamps_ms: list[int] | None = None
        if raw_timestamps is not None:
            if not isinstance(raw_timestamps, list):
                raise Stage2ToolError(
                    "Parameter 'timestamps_ms' must be a list of non-negative integers.",
                    error_type="invalid_arguments",
                )
            if len(raw_timestamps) < 1 or len(raw_timestamps) > MAX_VIDEO_FRAMES:
                raise Stage2ToolError(
                    f"Parameter 'timestamps_ms' must contain between 1 and {MAX_VIDEO_FRAMES} "
                    f"timestamps, got {len(raw_timestamps)}.",
                    error_type="invalid_arguments",
                )
            timestamps_ms = []
            for item in raw_timestamps:
                if not _is_strict_int(item) or item < 0:
                    raise Stage2ToolError(
                        f"Every timestamp in 'timestamps_ms' must be a non-negative integer, got {item!r}.",
                        error_type="invalid_arguments",
                    )
                timestamps_ms.append(item)

        num_frames = self._optional_int_in_range(
            args,
            "num_frames",
            default=DEFAULT_VIDEO_FRAMES,
            minimum=1,
            maximum=MAX_VIDEO_FRAMES,
        )
        max_width = self._optional_int_in_range(
            args,
            "max_width",
            default=DEFAULT_FRAME_MAX_WIDTH,
            minimum=_MIN_FRAME_MAX_WIDTH,
            maximum=_MAX_FRAME_MAX_WIDTH,
        )
        include_frame_bytes = self._optional_bool(args, "include_frame_bytes", default=True)
        asset_id, asset, resolved_path = self._resolve_active_asset(args)

        if asset.media_type != "video":
            raise Stage2ToolError(
                f"Asset '{asset_id}' has media_type='{asset.media_type}', not 'video'.",
                error_type="unsupported_media_type",
            )

        frame_meta, raw_attachments = extract_video_frames_jpeg(
            resolved_path,
            timestamps_ms=timestamps_ms,
            num_frames=num_frames,
            max_width=max_width,
            asset_id=asset_id,
        )

        attachments: tuple[ToolMediaAttachment, ...] = ()
        frame_bytes_attached = False
        warning: str | None = None
        if include_frame_bytes:
            total_bytes = sum(len(att.data) for att in raw_attachments)
            if total_bytes <= MAX_INLINE_MEDIA_BYTES:
                attachments = raw_attachments
                frame_bytes_attached = True
            else:
                warning = (
                    f"Extracted frames total {total_bytes} bytes, exceeding inline limit "
                    f"({MAX_INLINE_MEDIA_BYTES} bytes); returned metadata only."
                )

        data: dict[str, Any] = {
            "asset_id": asset_id,
            "ad_id": asset.ad_id,
            "is_peer_quarantined": asset.ad_id in self.context.peer_ad_ids,
            "media_path": asset.media_path,
            **frame_meta,
            "frame_bytes_attached": frame_bytes_attached,
        }
        if warning is not None:
            data["warning"] = warning

        return ToolExecutionResult(
            tool_name="extract_video_frames",
            status="ok",
            data=data,
            provenance=self._base_asset_provenance(asset_id, asset),
            attachments=attachments,
            assets_inspected=(asset_id,),
        )

    # --- Tool 6: extract_video_transcript ---
    def _tool_extract_video_transcript(self, args: dict[str, Any]) -> ToolExecutionResult:
        self._reject_unknown_keys(
            "extract_video_transcript",
            args,
            frozenset({"asset_id", "media_path"}),
        )
        asset_id, asset, resolved_path = self._resolve_active_asset(args)

        if asset.media_type != "video":
            raise Stage2ToolError(
                f"Asset '{asset_id}' has media_type='{asset.media_type}', not 'video'.",
                error_type="unsupported_media_type",
            )

        mp4_info = parse_mp4_boxes(resolved_path)
        sidecar = parse_sidecar_subtitles(resolved_path, self.context.dataset_dir)

        if sidecar is not None and sidecar["cues"]:
            data: dict[str, Any] = {
                "asset_id": asset_id,
                "ad_id": asset.ad_id,
                "is_peer_quarantined": asset.ad_id in self.context.peer_ad_ids,
                "media_path": asset.media_path,
                "transcript_available": True,
                "transcript_source": "sidecar_subtitle",
                "sidecar_path": sidecar["source_path"],
                "sidecar_format": sidecar["format"],
                "full_text": sidecar["full_text"],
                "cues": sidecar["cues"],
                "embedded_subtitle_track_present": bool(mp4_info["has_subtitle_track"]),
                "subtitle_track_codecs": list(mp4_info["subtitle_track_codecs"]),
            }
        else:
            has_embedded = bool(mp4_info["has_subtitle_track"])
            reason = (
                "An embedded subtitle track exists in the MP4 container, but offline embedded "
                "subtitle decoding and speech-to-text transcription are unavailable. "
                "Do not infer or fabricate spoken dialogue."
                if has_embedded
                else (
                    "No sidecar subtitle file (.vtt/.srt) or embedded subtitle track was found, "
                    "and offline speech-to-text transcription is unavailable. "
                    "Do not invent or speculate spoken dialogue."
                )
            )
            data = {
                "asset_id": asset_id,
                "ad_id": asset.ad_id,
                "is_peer_quarantined": asset.ad_id in self.context.peer_ad_ids,
                "media_path": asset.media_path,
                "transcript_available": False,
                "transcript_source": None,
                "full_text": None,
                "cues": [],
                "embedded_subtitle_track_present": has_embedded,
                "subtitle_track_codecs": list(mp4_info["subtitle_track_codecs"]),
                "reason": reason,
            }

        return ToolExecutionResult(
            tool_name="extract_video_transcript",
            status="ok",
            data=data,
            provenance=self._base_asset_provenance(asset_id, asset),
            assets_inspected=(asset_id,),
        )

    # --- Tool 7: get_video_audio ---
    def _tool_get_video_audio(self, args: dict[str, Any]) -> ToolExecutionResult:
        self._reject_unknown_keys(
            "get_video_audio",
            args,
            frozenset({"asset_id", "media_path", "include_media_bytes"}),
        )
        include_bytes = self._optional_bool(args, "include_media_bytes", default=False)
        asset_id, asset, resolved_path = self._resolve_active_asset(args)

        if asset.media_type != "video":
            raise Stage2ToolError(
                f"Asset '{asset_id}' has media_type='{asset.media_type}', not 'video'.",
                error_type="unsupported_media_type",
            )

        mp4_info = parse_mp4_boxes(resolved_path)
        file_size = resolved_path.stat().st_size
        has_audio = bool(mp4_info["has_audio_track"])
        audio_codecs = list(mp4_info["audio_codecs"])
        audio_codec = audio_codecs[0] if audio_codecs else None

        attachments: tuple[ToolMediaAttachment, ...] = ()
        media_bytes_attached = False
        delivery_mode = "metadata_only"
        warning: str

        if include_bytes and has_audio:
            if file_size <= MAX_INLINE_MEDIA_BYTES:
                mime_type = guess_mime_type(asset.file_ext, asset.media_type)
                raw_bytes = resolved_path.read_bytes()
                display_name = f"{asset_id.replace(':', '_')}{asset.file_ext}"
                attachments = (
                    ToolMediaAttachment(
                        data=raw_bytes,
                        mime_type=mime_type,
                        display_name=display_name,
                    ),
                )
                media_bytes_attached = True
                delivery_mode = "mp4_container_with_audio"
                warning = (
                    "Separate audio-only extraction is unavailable offline; attached the full "
                    "MP4 container containing the audio track for multimodal inspection."
                )
            else:
                warning = (
                    f"Separate audio-only extraction is unavailable offline and container size "
                    f"({file_size} bytes) exceeds inline limit ({MAX_INLINE_MEDIA_BYTES} bytes); "
                    "returned audio track metadata only."
                )
        elif not has_audio:
            warning = (
                "No audio track ('soun') was detected in this video container; "
                "separate audio extraction is unavailable and no audio bytes were attached."
            )
        else:
            warning = (
                "Separate audio-only extraction is unavailable offline; returned audio track "
                "metadata only (set include_media_bytes=true to attach the full MP4 container)."
            )

        return ToolExecutionResult(
            tool_name="get_video_audio",
            status="ok",
            data={
                "asset_id": asset_id,
                "ad_id": asset.ad_id,
                "is_peer_quarantined": asset.ad_id in self.context.peer_ad_ids,
                "media_path": asset.media_path,
                "has_audio_track": has_audio,
                "audio_codec": audio_codec,
                "audio_codecs": audio_codecs,
                "audio_channels": mp4_info["audio_channels"],
                "audio_sample_rate_hz": mp4_info["audio_sample_rate_hz"],
                "file_size_bytes": file_size,
                "separate_audio_extraction_available": False,
                "delivery_mode": delivery_mode,
                "media_bytes_attached": media_bytes_attached,
                "warning": warning,
            },
            provenance=self._base_asset_provenance(asset_id, asset),
            attachments=attachments,
            assets_inspected=(asset_id,),
        )

    # --- Tool 8: get_video_segment_metrics ---
    def _tool_get_video_segment_metrics(self, args: dict[str, Any]) -> ToolExecutionResult:
        self._reject_unknown_keys(
            "get_video_segment_metrics",
            args,
            frozenset({"ad_id", "delivery_id"}),
        )
        ad_id = self._optional_nonempty_str(args, "ad_id")
        delivery_id = self._optional_nonempty_str(args, "delivery_id")

        if ad_id is None and delivery_id is None:
            raise Stage2ToolError(
                "Either 'ad_id' or 'delivery_id' must be provided.",
                error_type="invalid_arguments",
            )

        if ad_id is not None and ad_id not in self.context.ads_by_id:
            raise Stage2ToolError(
                f"Advertisement '{ad_id}' was not found in the active case.",
                error_type="not_found_in_active_case",
            )
        if delivery_id is not None and delivery_id not in self.context.deliveries_by_id:
            raise Stage2ToolError(
                f"Delivery '{delivery_id}' was not found in the active case on or before as_of.",
                error_type="not_found_in_active_case",
            )

        if ad_id is not None and delivery_id is not None:
            view = self.context.deliveries_by_id[delivery_id]
            if view.delivery.ad_id != ad_id:
                raise Stage2ToolError(
                    f"Delivery '{delivery_id}' belongs to '{view.delivery.ad_id}', not '{ad_id}'.",
                    error_type="not_found_in_active_case",
                )
            segments = self.context.segments_by_delivery_id.get(delivery_id, ())
        elif delivery_id is not None:
            segments = self.context.segments_by_delivery_id.get(delivery_id, ())
        else:
            assert ad_id is not None
            segments = self.context.segments_by_ad_id.get(ad_id, ())

        initial_start_by_delivery: dict[str, int] = {}
        for seg in segments:
            if (
                seg.delivery_id not in initial_start_by_delivery
                and seg.playbacks_at_start is not None
                and seg.playbacks_at_start > 0
            ):
                initial_start_by_delivery[seg.delivery_id] = seg.playbacks_at_start

        segment_rows: list[dict[str, Any]] = []
        source_ids: set[str] = set()
        if ad_id is not None:
            source_ids.add(ad_id)
        if delivery_id is not None:
            source_ids.add(delivery_id)

        for seg in segments:
            view = self.context.deliveries_by_id[seg.delivery_id]
            source_ids.add(seg.segment_report_id)
            source_ids.add(seg.delivery_id)
            source_ids.add(view.delivery.ad_id)

            start_pb = seg.playbacks_at_start
            end_pb = seg.playbacks_at_end
            cta_clicks = seg.cta_clicks

            retention_rate: float | None = None
            dropoff_count: int | None = None
            dropoff_rate: float | None = None
            if start_pb is not None and end_pb is not None:
                dropoff_count = start_pb - end_pb
                if start_pb > 0:
                    retention_rate = round(end_pb / start_pb, 4)
                    dropoff_rate = round(dropoff_count / start_pb, 4)

            ctr_from_start: float | None = None
            if cta_clicks is not None and start_pb is not None and start_pb > 0:
                ctr_from_start = round(cta_clicks / start_pb, 4)

            init_pb = initial_start_by_delivery.get(seg.delivery_id)
            cumulative_retention: float | None = None
            if init_pb is not None and init_pb > 0 and end_pb is not None:
                cumulative_retention = round(end_pb / init_pb, 4)

            segment_rows.append(
                {
                    "segment_report_id": seg.segment_report_id,
                    "delivery_id": seg.delivery_id,
                    "ad_id": view.delivery.ad_id,
                    "scope_id": view.delivery.scope_id,
                    "scope_type": view.scope_type,
                    "is_peer_quarantined": view.scope_type == "peer",
                    "segment_start_ms": seg.segment_start_ms,
                    "segment_end_ms": seg.segment_end_ms,
                    "segment_duration_ms": seg.segment_end_ms - seg.segment_start_ms,
                    "playbacks_at_start": start_pb,
                    "playbacks_at_end": end_pb,
                    "cta_clicks": cta_clicks,
                    "reported_on": seg.reported_on,
                    "segment_retention_rate": retention_rate,
                    "segment_dropoff_count": dropoff_count,
                    "segment_dropoff_rate": dropoff_rate,
                    "cta_click_rate_from_start": ctr_from_start,
                    "cumulative_retention_from_initial_start": cumulative_retention,
                }
            )

        return ToolExecutionResult(
            tool_name="get_video_segment_metrics",
            status="ok",
            data={
                "ad_id": ad_id,
                "delivery_id": delivery_id,
                "segment_count": len(segment_rows),
                "segments": segment_rows,
            },
            provenance={
                "case_id": self.context.evidence.case.case_id,
                "as_of": self.context.evidence.case.as_of,
                "source_ids": sorted(source_ids, key=natural_sort_key),
                "table": "video_segment_metrics",
            },
        )

    # --- Tool 9: get_ad_creative_summary ---
    def _tool_get_ad_creative_summary(self, args: dict[str, Any]) -> ToolExecutionResult:
        self._reject_unknown_keys("get_ad_creative_summary", args, frozenset({"ad_id"}))
        ad_id = self._require_nonempty_str(args, "ad_id")

        ad = self.context.ads_by_id.get(ad_id)
        if ad is None:
            raise Stage2ToolError(
                f"Advertisement '{ad_id}' was not found in the active case.",
                error_type="not_found_in_active_case",
            )

        media_assets = []
        for asset in self.context.assets_by_ad_id.get(ad_id, ()):
            aid = _canonical_asset_id(asset)
            fp = self.context.asset_fingerprints.get(aid)
            media_assets.append(
                {
                    "asset_id": aid,
                    "position": asset.position,
                    "media_path": asset.media_path,
                    "media_type": asset.media_type,
                    "file_ext": asset.file_ext,
                    "mime_type": guess_mime_type(asset.file_ext, asset.media_type),
                    "sha256": fp.sha256 if fp is not None else None,
                    "identical_to_asset_ids": (
                        list(fp.identical_to_asset_ids) if fp is not None else []
                    ),
                }
            )

        return ToolExecutionResult(
            tool_name="get_ad_creative_summary",
            status="ok",
            data={
                "ad_id": ad.ad_id,
                "ad_source": ad.ad_source,
                "is_peer_quarantined": ad.ad_id in self.context.peer_ad_ids,
                "precomputed_creative_summary_available": False,
                "summary_source": None,
                "catalog_metadata": {
                    "ad_id": ad.ad_id,
                    "campaign_id": ad.campaign_id,
                    "brand": ad.brand,
                    "ad_source": ad.ad_source,
                    "cta": ad.cta,
                    "ad_copy": ad.ad_copy,
                    "media_path": ad.media_path,
                    "media_assets": media_assets,
                },
                "limitation_note": (
                    "No precomputed creative summary table or field exists in this dataset. "
                    "Only verified catalog metadata from ads and ad_media_assets is returned; "
                    "use media inspection tools for visual or video details."
                ),
            },
            provenance={
                "case_id": self.context.evidence.case.case_id,
                "as_of": self.context.evidence.case.as_of,
                "source_ids": [ad.ad_id],
                "table": "ads+ad_media_assets",
            },
        )

    # --- Tool 10: grep ---
    def _tool_grep(self, args: dict[str, Any]) -> ToolExecutionResult:
        self._reject_unknown_keys(
            "grep",
            args,
            frozenset({"query", "scope", "case_sensitive", "max_matches"}),
        )
        raw_query = args.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            raise Stage2ToolError(
                "Parameter 'query' must be a non-empty string.",
                error_type="invalid_arguments",
            )
        if len(raw_query) > _MAX_GREP_QUERY_LEN:
            raise Stage2ToolError(
                f"Parameter 'query' length ({len(raw_query)}) exceeds maximum of {_MAX_GREP_QUERY_LEN}.",
                error_type="invalid_arguments",
            )

        scope = self._optional_nonempty_str(args, "scope") or "all"
        if scope not in GREP_SCOPES:
            raise Stage2ToolError(
                f"Invalid scope {scope!r}. Must be one of {list(GREP_SCOPES)}.",
                error_type="invalid_arguments",
            )

        case_sensitive = self._optional_bool(args, "case_sensitive", default=True)
        max_matches = self._optional_int_in_range(
            args,
            "max_matches",
            default=_DEFAULT_GREP_MATCHES,
            minimum=1,
            maximum=_MAX_GREP_MATCHES,
        )

        needle = raw_query if case_sensitive else raw_query.lower()
        matches: list[dict[str, Any]] = []
        total_found = 0
        matched_sources: set[str] = set()
        searched_scopes: set[str] = set()

        for doc in self.context.corpus_docs:
            if scope != "all" and doc.scope != scope:
                continue
            searched_scopes.add(doc.scope)
            for line_idx, line in enumerate(doc.lines, start=1):
                haystack = line if case_sensitive else line.lower()
                pos = haystack.find(needle)
                if pos == -1:
                    continue
                total_found += 1
                if len(matches) < max_matches:
                    start = max(0, pos - _GREP_EXCERPT_WINDOW // 2)
                    end = min(len(line), pos + len(raw_query) + _GREP_EXCERPT_WINDOW // 2)
                    excerpt = line[start:end]
                    if start > 0:
                        excerpt = "..." + excerpt
                    if end < len(line):
                        excerpt = excerpt + "..."
                    matches.append(
                        {
                            "scope": doc.scope,
                            "source_id": doc.source_id,
                            "line_number": line_idx,
                            "excerpt": excerpt,
                        }
                    )
                    matched_sources.add(doc.source_id)

        return ToolExecutionResult(
            tool_name="grep",
            status="ok",
            data={
                "query": raw_query,
                "scope": scope,
                "case_sensitive": case_sensitive,
                "max_matches": max_matches,
                "total_matches_found": total_found,
                "truncated": total_found > max_matches,
                "matches": matches,
            },
            provenance={
                "case_id": self.context.evidence.case.case_id,
                "as_of": self.context.evidence.case.as_of,
                "source_ids": sorted(matched_sources, key=natural_sort_key),
                "searched_scopes": sorted(searched_scopes),
            },
        )


__all__ = [
    "GREP_SCOPES",
    "Stage2ToolContext",
    "Stage2ToolRegistry",
]
