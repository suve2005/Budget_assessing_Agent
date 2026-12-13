"""Read-only media path safety, image inspection, MP4 box parsing, and video frame extraction."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import Path
import re
import struct
from typing import Any

from campaign_prep.models import AdMediaAsset
from stage1_context.models import natural_sort_key

from .models import (
    DEFAULT_FRAME_JPEG_QUALITY,
    DEFAULT_FRAME_MAX_WIDTH,
    DEFAULT_VIDEO_FRAMES,
    AssetFingerprint,
    Stage2ToolError,
    ToolMediaAttachment,
)

_SHA256_CHUNK_SIZE: int = 65536

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SUBTITLE_HANDLERS = frozenset({"text", "sbtl", "subt", "clcp"})
_CONTAINER_BOX_TYPES = frozenset({"moov", "trak", "mdia", "minf", "stbl"})
_MIME_BY_EXT: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}
_SUBTITLE_TIMING_RE = re.compile(
    r"^\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*"
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _orientation_label(width: int, height: int) -> str:
    if width > height:
        return "landscape"
    if height > width:
        return "portrait"
    return "square"


def resolve_safe_media_path(dataset_dir: Path, relative_media_path: str) -> Path:
    """Resolve a dataset-relative media path while blocking path traversal and symlink escapes."""
    if not isinstance(relative_media_path, str):
        raise Stage2ToolError(
            "Media path must be a non-empty relative string.",
            error_type="path_traversal_denied",
        )
    raw = relative_media_path.strip()
    if not raw or "\x00" in raw:
        raise Stage2ToolError(
            f"Invalid media path: {relative_media_path!r}.",
            error_type="path_traversal_denied",
        )
    if raw.startswith(("/", "\\")) or _WINDOWS_DRIVE_RE.match(raw):
        raise Stage2ToolError(
            f"Absolute or drive-qualified media path is not allowed: {relative_media_path!r}.",
            error_type="path_traversal_denied",
        )

    parts = [part for part in re.split(r"[/\\]+", raw) if part]
    if not parts or any(part == ".." for part in parts):
        raise Stage2ToolError(
            f"Path traversal segment ('..') is not allowed in media path: {relative_media_path!r}.",
            error_type="path_traversal_denied",
        )

    root = Path(dataset_dir).resolve()
    candidate = root.joinpath(*parts)
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise Stage2ToolError(
            f"Could not resolve media path {relative_media_path!r}: {exc}",
            error_type="path_traversal_denied",
        ) from exc

    if not resolved.is_relative_to(root):
        raise Stage2ToolError(
            f"Resolved media path escapes dataset root: {relative_media_path!r}.",
            error_type="path_traversal_denied",
        )
    return resolved


def guess_mime_type(file_ext: str, media_type: str = "") -> str:
    """Return canonical MIME type from file extension (with deterministic fallback)."""
    normalized_ext = (file_ext or "").strip().lower()
    if normalized_ext and not normalized_ext.startswith("."):
        normalized_ext = f".{normalized_ext}"
    if normalized_ext in _MIME_BY_EXT:
        return _MIME_BY_EXT[normalized_ext]
    _ = media_type
    return "application/octet-stream"


def compute_file_sha256(path: Path) -> str:
    """Compute a read-only 64 KiB chunked SHA-256 hex digest for a local file."""
    target = Path(path)
    if not target.is_file():
        raise Stage2ToolError(
            f"Media file does not exist: {target.name}",
            error_type="file_not_found",
        )
    digest = hashlib.sha256()
    try:
        with target.open("rb") as fh:
            while True:
                chunk = fh.read(_SHA256_CHUNK_SIZE)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise Stage2ToolError(
            f"Failed to read media file '{target.name}' for SHA-256 hashing: {exc}",
            error_type="media_inspection_failed",
        ) from exc
    return digest.hexdigest()


def build_active_asset_fingerprints(
    assets: Sequence[AdMediaAsset],
    dataset_dir: Path,
) -> tuple[dict[str, AssetFingerprint], tuple[tuple[str, tuple[str, ...]], ...]]:
    """Fingerprint active-case media assets and detect byte-identical asset groups via SHA-256."""
    sorted_assets = sorted(
        assets,
        key=lambda m: (natural_sort_key(m.ad_id), m.position),
    )

    provisional: list[
        tuple[str, AdMediaAsset, bool, int | None, str | None]
    ] = []
    aids_by_sha: dict[str, list[str]] = {}

    for asset in sorted_assets:
        aid = f"{asset.ad_id}:asset_{asset.position}"
        exists_on_disk = False
        file_size_bytes: int | None = None
        sha256_hex: str | None = None
        try:
            resolved = resolve_safe_media_path(dataset_dir, asset.media_path)
            if resolved.is_file():
                file_size_bytes = int(resolved.stat().st_size)
                sha256_hex = compute_file_sha256(resolved)
                exists_on_disk = True
        except (Stage2ToolError, OSError):
            exists_on_disk = False
            file_size_bytes = None
            sha256_hex = None

        provisional.append((aid, asset, exists_on_disk, file_size_bytes, sha256_hex))
        if sha256_hex is not None:
            aids_by_sha.setdefault(sha256_hex, []).append(aid)

    identical_groups_list: list[tuple[str, tuple[str, ...]]] = []
    group_by_sha: dict[str, tuple[str, ...]] = {}
    for sha_hex, group_aids in aids_by_sha.items():
        if len(group_aids) >= 2:
            sorted_group = tuple(sorted(group_aids, key=natural_sort_key))
            group_by_sha[sha_hex] = sorted_group
            identical_groups_list.append((sha_hex, sorted_group))

    identical_groups_list.sort(
        key=lambda item: (natural_sort_key(item[1][0]), item[0])
    )
    identical_groups = tuple(identical_groups_list)

    fingerprints: dict[str, AssetFingerprint] = {}
    for aid, asset, exists_on_disk, file_size_bytes, sha256_hex in provisional:
        identical_others: tuple[str, ...] = ()
        if sha256_hex is not None and sha256_hex in group_by_sha:
            identical_others = tuple(
                other for other in group_by_sha[sha256_hex] if other != aid
            )
        fingerprints[aid] = AssetFingerprint(
            asset_id=aid,
            ad_id=asset.ad_id,
            media_path=asset.media_path,
            media_type=asset.media_type,
            exists_on_disk=exists_on_disk,
            file_size_bytes=file_size_bytes,
            sha256=sha256_hex,
            identical_to_asset_ids=identical_others,
        )

    return fingerprints, identical_groups


def _import_pil_image() -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise Stage2ToolError(
            "Pillow is not installed. Install it via `pip install -r code/requirements.txt`.",
            error_type="dependency_missing",
        ) from exc
    return Image


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise Stage2ToolError(
            "opencv-python is not installed. Install it via `pip install -r code/requirements.txt`.",
            error_type="dependency_missing",
        ) from exc
    return cv2


def inspect_image_file(path: Path) -> dict[str, Any]:
    """Inspect a local image file read-only with Pillow and return technical properties."""
    target = Path(path)
    if not target.is_file():
        raise Stage2ToolError(
            f"Image file does not exist: {target.name}",
            error_type="file_not_found",
        )

    Image = _import_pil_image()
    try:
        file_size_bytes = target.stat().st_size
        with Image.open(target) as img:
            width, height = img.size
            image_format = img.format
            color_mode = img.mode
            is_animated = bool(getattr(img, "is_animated", False))
            n_frames = int(getattr(img, "n_frames", 1))
            exif_orientation: int | None = None
            try:
                exif = img.getexif()
                raw_orient = exif.get(274) if exif else None
                if isinstance(raw_orient, int) and not isinstance(raw_orient, bool):
                    exif_orientation = raw_orient
            except Exception:
                exif_orientation = None
    except Stage2ToolError:
        raise
    except Exception as exc:
        raise Stage2ToolError(
            f"Failed to inspect image file '{target.name}': {exc}",
            error_type="media_inspection_failed",
        ) from exc

    if width <= 0 or height <= 0:
        raise Stage2ToolError(
            f"Image file '{target.name}' reported invalid dimensions ({width}x{height}).",
            error_type="media_inspection_failed",
        )

    return {
        "width": int(width),
        "height": int(height),
        "aspect_ratio": round(width / height, 4),
        "orientation": _orientation_label(int(width), int(height)),
        "image_format": image_format,
        "color_mode": color_mode,
        "file_size_bytes": int(file_size_bytes),
        "is_animated": is_animated,
        "n_frames": n_frames,
        "exif_orientation": exif_orientation,
    }


def _decode_fourcc(raw: bytes) -> str:
    return raw.decode("latin-1").strip("\x00 ")


def _iter_iso_boxes(
    data: bytes,
    start: int,
    end: int,
) -> list[tuple[str, int, int]]:
    """Return bounded list of (box_type, body_start, box_end) tuples in [start, end)."""
    boxes: list[tuple[str, int, int]] = []
    offset = start
    while offset + 8 <= end:
        size, raw_type = struct.unpack_from(">I4s", data, offset)
        header_size = 8
        if size == 1:
            if offset + 16 > end:
                break
            (size,) = struct.unpack_from(">Q", data, offset + 8)
            header_size = 16
        elif size == 0:
            size = end - offset

        if size < header_size or offset + size > end:
            break

        box_type = _decode_fourcc(raw_type)
        boxes.append((box_type, offset + header_size, offset + size))
        offset += size
    return boxes


def _parse_mvhd(data: bytes, body_start: int, body_end: int) -> float | None:
    if body_start + 4 > body_end:
        return None
    version = data[body_start]
    if version == 0:
        if body_start + 20 > body_end:
            return None
        timescale, duration = struct.unpack_from(">II", data, body_start + 12)
    elif version == 1:
        if body_start + 32 > body_end:
            return None
        timescale, duration = struct.unpack_from(">IQ", data, body_start + 20)
    else:
        return None
    if timescale <= 0:
        return None
    return round(duration / timescale, 4)


def _parse_hdlr(data: bytes, body_start: int, body_end: int) -> str | None:
    if body_start + 12 > body_end:
        return None
    return _decode_fourcc(data[body_start + 8 : body_start + 12])


def _parse_stsd_entries(
    data: bytes,
    body_start: int,
    body_end: int,
) -> list[tuple[str, int, int]]:
    if body_start + 8 > body_end:
        return []
    (entry_count,) = struct.unpack_from(">I", data, body_start + 4)
    entries: list[tuple[str, int, int]] = []
    offset = body_start + 8
    for _ in range(min(entry_count, 64)):
        if offset + 8 > body_end:
            break
        entry_size, raw_fourcc = struct.unpack_from(">I4s", data, offset)
        if entry_size < 8 or offset + entry_size > body_end:
            break
        entries.append((_decode_fourcc(raw_fourcc), offset + 8, offset + entry_size))
        offset += entry_size
    return entries


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def parse_mp4_boxes(path: Path) -> dict[str, Any]:
    """Parse ISO-BMFF/MP4 moov/mvhd/trak/hdlr/stsd boxes using stdlib struct only."""
    target = Path(path)
    if not target.is_file():
        raise Stage2ToolError(
            f"Video file does not exist: {target.name}",
            error_type="file_not_found",
        )

    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise Stage2ToolError(
            f"Failed to read video file '{target.name}': {exc}",
            error_type="media_inspection_failed",
        ) from exc

    mvhd_duration_seconds: float | None = None
    video_codecs: list[str] = []
    has_audio_track = False
    audio_codecs: list[str] = []
    audio_channels: int | None = None
    audio_sample_rate_hz: int | None = None
    has_subtitle_track = False
    subtitle_track_codecs: list[str] = []

    top_boxes = _iter_iso_boxes(raw, 0, len(raw))
    for box_type, moov_start, moov_end in top_boxes:
        if box_type != "moov":
            continue
        for child_type, child_start, child_end in _iter_iso_boxes(raw, moov_start, moov_end):
            if child_type == "mvhd" and mvhd_duration_seconds is None:
                mvhd_duration_seconds = _parse_mvhd(raw, child_start, child_end)
            elif child_type == "trak":
                handler_type: str | None = None
                stsd_entries: list[tuple[str, int, int]] = []
                for trak_type, trak_start, trak_end in _iter_iso_boxes(raw, child_start, child_end):
                    if trak_type != "mdia":
                        continue
                    for mdia_type, mdia_start, mdia_end in _iter_iso_boxes(raw, trak_start, trak_end):
                        if mdia_type == "hdlr":
                            handler_type = _parse_hdlr(raw, mdia_start, mdia_end)
                        elif mdia_type == "minf":
                            for minf_type, minf_start, minf_end in _iter_iso_boxes(
                                raw, mdia_start, mdia_end
                            ):
                                if minf_type != "stbl":
                                    continue
                                for stbl_type, stbl_start, stbl_end in _iter_iso_boxes(
                                    raw, minf_start, minf_end
                                ):
                                    if stbl_type == "stsd":
                                        stsd_entries.extend(
                                            _parse_stsd_entries(raw, stbl_start, stbl_end)
                                        )

                if handler_type == "vide":
                    for fourcc, _, _ in stsd_entries:
                        video_codecs.append(fourcc)
                elif handler_type == "soun":
                    has_audio_track = True
                    for fourcc, entry_body_start, entry_body_end in stsd_entries:
                        audio_codecs.append(fourcc)
                        # AudioSampleEntry body layout (after 8-byte sample entry header):
                        # +0..+6 reserved, +6..+8 data_ref_idx, +8..+16 reserved[2],
                        # +16..+18 channelcount (uint16), +18..+24 samplesize/predef/res,
                        # +24..+28 samplerate (16.16 fixed-point uint32).
                        if audio_channels is None and entry_body_start + 18 <= entry_body_end:
                            (ch,) = struct.unpack_from(">H", raw, entry_body_start + 16)
                            if ch > 0:
                                audio_channels = int(ch)
                        if audio_sample_rate_hz is None and entry_body_start + 28 <= entry_body_end:
                            (sr_fixed,) = struct.unpack_from(">I", raw, entry_body_start + 24)
                            sr_hz = sr_fixed >> 16
                            if sr_hz > 0:
                                audio_sample_rate_hz = int(sr_hz)
                elif handler_type in _SUBTITLE_HANDLERS:
                    has_subtitle_track = True
                    for fourcc, _, _ in stsd_entries:
                        subtitle_track_codecs.append(fourcc)

    return {
        "mvhd_duration_seconds": mvhd_duration_seconds,
        "video_codecs": _dedupe_preserve_order(video_codecs),
        "has_audio_track": has_audio_track,
        "audio_codecs": _dedupe_preserve_order(audio_codecs),
        "audio_channels": audio_channels,
        "audio_sample_rate_hz": audio_sample_rate_hz,
        "has_subtitle_track": has_subtitle_track,
        "subtitle_track_codecs": _dedupe_preserve_order(subtitle_track_codecs),
    }


def _decode_cv2_fourcc(fourcc_int: int) -> str | None:
    if fourcc_int <= 0:
        return None
    chars = [chr((fourcc_int >> (8 * shift)) & 0xFF) for shift in range(4)]
    text = "".join(chars).strip("\x00 ")
    if text and all(32 <= ord(c) < 127 for c in text):
        return text
    return None


def inspect_video_file(path: Path) -> dict[str, Any]:
    """Inspect a local video file read-only with OpenCV and stdlib MP4 box parsing."""
    target = Path(path)
    if not target.is_file():
        raise Stage2ToolError(
            f"Video file does not exist: {target.name}",
            error_type="file_not_found",
        )

    cv2 = _import_cv2()
    mp4_info = parse_mp4_boxes(target)
    file_size_bytes = target.stat().st_size

    cap = cv2.VideoCapture(str(target))
    try:
        if not cap.isOpened():
            raise Stage2ToolError(
                f"Failed to open video file '{target.name}' with OpenCV.",
                error_type="media_inspection_failed",
            )
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cv2_fourcc = _decode_cv2_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC)))
    except Stage2ToolError:
        raise
    except Exception as exc:
        raise Stage2ToolError(
            f"Failed to inspect video file '{target.name}': {exc}",
            error_type="media_inspection_failed",
        ) from exc
    finally:
        cap.release()

    if width <= 0 or height <= 0:
        raise Stage2ToolError(
            f"Video file '{target.name}' reported invalid dimensions ({width}x{height}).",
            error_type="media_inspection_failed",
        )

    fps: float | None = round(raw_fps, 4) if raw_fps > 0 else None
    duration_seconds: float | None = None
    if raw_fps > 0 and frame_count > 0:
        duration_seconds = round(frame_count / raw_fps, 4)
    elif mp4_info["mvhd_duration_seconds"] is not None:
        duration_seconds = mp4_info["mvhd_duration_seconds"]

    duration_ms: int | None = (
        int(round(duration_seconds * 1000)) if duration_seconds is not None else None
    )
    video_codec = mp4_info["video_codecs"][0] if mp4_info["video_codecs"] else cv2_fourcc
    audio_codec = mp4_info["audio_codecs"][0] if mp4_info["audio_codecs"] else None

    return {
        "width": width,
        "height": height,
        "aspect_ratio": round(width / height, 4),
        "orientation": _orientation_label(width, height),
        "fps": fps,
        "frame_count": frame_count,
        "duration_seconds": duration_seconds,
        "duration_ms": duration_ms,
        "file_size_bytes": int(file_size_bytes),
        "video_codec": video_codec,
        "has_audio_track": bool(mp4_info["has_audio_track"]),
        "audio_codec": audio_codec,
        "audio_channels": mp4_info["audio_channels"],
        "audio_sample_rate_hz": mp4_info["audio_sample_rate_hz"],
        "has_subtitle_track": bool(mp4_info["has_subtitle_track"]),
        "subtitle_track_codecs": list(mp4_info["subtitle_track_codecs"]),
    }


def extract_video_frames_jpeg(
    path: Path,
    *,
    timestamps_ms: Sequence[int] | None = None,
    num_frames: int = DEFAULT_VIDEO_FRAMES,
    max_width: int = DEFAULT_FRAME_MAX_WIDTH,
    jpeg_quality: int = DEFAULT_FRAME_JPEG_QUALITY,
    asset_id: str,
) -> tuple[dict[str, Any], tuple[ToolMediaAttachment, ...]]:
    """Sample frames from a local video in memory and return metadata + JPEG attachments."""
    target = Path(path)
    if not target.is_file():
        raise Stage2ToolError(
            f"Video file does not exist: {target.name}",
            error_type="file_not_found",
        )

    cv2 = _import_cv2()
    cap = cv2.VideoCapture(str(target))
    try:
        if not cap.isOpened():
            raise Stage2ToolError(
                f"Failed to open video file '{target.name}' for frame extraction.",
                error_type="media_inspection_failed",
            )
        src_width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        src_height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        duration_ms: int = 0
        if fps > 0 and frame_count > 0:
            duration_ms = int(round((frame_count / fps) * 1000.0))
        else:
            mp4_info = parse_mp4_boxes(target)
            if mp4_info["mvhd_duration_seconds"] is not None:
                duration_ms = int(round(mp4_info["mvhd_duration_seconds"] * 1000.0))

        max_seek_ms = max(0, duration_ms - 1) if duration_ms > 0 else 0
        target_specs: list[tuple[int, int, bool]] = []
        if timestamps_ms is not None:
            for req_ts in timestamps_ms:
                req_int = int(req_ts)
                if duration_ms > 0 and req_int > max_seek_ms:
                    target_specs.append((req_int, max_seek_ms, True))
                elif req_int < 0:
                    target_specs.append((req_int, 0, True))
                else:
                    target_specs.append((req_int, req_int, False))
        else:
            count = int(num_frames)
            if count <= 1:
                mid = int(round(duration_ms * 0.5)) if duration_ms > 0 else 0
                target_specs.append((mid, min(mid, max_seek_ms), False))
            else:
                for i in range(count):
                    frac = 0.05 + 0.90 * (i / (count - 1))
                    ts = int(round(duration_ms * frac)) if duration_ms > 0 else 0
                    target_specs.append((ts, min(ts, max_seek_ms), False))

        safe_asset_prefix = asset_id.replace(":", "_")
        frame_records: list[dict[str, Any]] = []
        attachments: list[ToolMediaAttachment] = []

        for idx, (requested_ms, seek_ms, was_clamped) in enumerate(target_specs):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(seek_ms))
            ok, frame = cap.read()
            if (not ok or frame is None) and fps > 0 and frame_count > 0:
                fallback_idx = min(
                    max(0, int(round((seek_ms / 1000.0) * fps))),
                    max(0, frame_count - 1),
                )
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(fallback_idx))
                ok, frame = cap.read()
            if (not ok or frame is None) and frame_count > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                ok, frame = cap.read()
            if not ok or frame is None:
                raise Stage2ToolError(
                    f"Could not decode video frame at {seek_ms}ms for '{target.name}'.",
                    error_type="media_inspection_failed",
                )

            pos_ms_raw = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            actual_ms = (
                int(round(pos_ms_raw))
                if pos_ms_raw >= 0 and (pos_ms_raw > 0 or seek_ms == 0)
                else seek_ms
            )

            fh, fw = frame.shape[:2]
            if fw > max_width:
                scale = max_width / float(fw)
                new_w = int(max_width)
                new_h = max(1, int(round(fh * scale)))
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
                fh, fw = frame.shape[:2]

            encoded_ok, buf = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
            )
            if not encoded_ok:
                raise Stage2ToolError(
                    f"Failed to encode JPEG frame at {actual_ms}ms for '{target.name}'.",
                    error_type="media_inspection_failed",
                )

            jpeg_bytes = buf.tobytes()
            display_name = f"{safe_asset_prefix}_frame_{idx}_{actual_ms}ms.jpg"
            attachments.append(
                ToolMediaAttachment(
                    data=jpeg_bytes,
                    mime_type="image/jpeg",
                    display_name=display_name,
                )
            )
            frame_records.append(
                {
                    "frame_index": idx,
                    "requested_timestamp_ms": requested_ms,
                    "actual_timestamp_ms": actual_ms,
                    "clamped": was_clamped,
                    "width": int(fw),
                    "height": int(fh),
                    "mime_type": "image/jpeg",
                    "byte_length": len(jpeg_bytes),
                    "display_name": display_name,
                }
            )
    except Stage2ToolError:
        raise
    except Exception as exc:
        raise Stage2ToolError(
            f"Video frame extraction failed for '{target.name}': {exc}",
            error_type="media_inspection_failed",
        ) from exc
    finally:
        cap.release()

    metadata = {
        "source_width": src_width,
        "source_height": src_height,
        "duration_ms": duration_ms,
        "frame_count_extracted": len(frame_records),
        "frames": frame_records,
    }
    return metadata, tuple(attachments)


def _timestamp_to_ms(hours: str | None, minutes: str, seconds: str, millis: str) -> int:
    h = int(hours) if hours is not None else 0
    m = int(minutes)
    s = int(seconds)
    ms = int(millis)
    return ((h * 3600) + (m * 60) + s) * 1000 + ms


def _parse_subtitle_cues(raw_text: str) -> list[dict[str, Any]]:
    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", text.strip())
    cues: list[dict[str, Any]] = []
    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        if lines[0].upper().startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        timing_idx: int | None = None
        timing_match: re.Match[str] | None = None
        for idx, line in enumerate(lines):
            match = _SUBTITLE_TIMING_RE.match(line)
            if match is not None:
                timing_idx = idx
                timing_match = match
                break
        if timing_idx is None or timing_match is None:
            continue
        start_ms = _timestamp_to_ms(
            timing_match.group(1),
            timing_match.group(2),
            timing_match.group(3),
            timing_match.group(4),
        )
        end_ms = _timestamp_to_ms(
            timing_match.group(5),
            timing_match.group(6),
            timing_match.group(7),
            timing_match.group(8),
        )
        cue_lines = [
            _HTML_TAG_RE.sub("", line).strip() for line in lines[timing_idx + 1 :]
        ]
        cue_text = " ".join(part for part in cue_lines if part).strip()
        if not cue_text:
            continue
        cues.append(
            {
                "index": len(cues) + 1,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": cue_text,
            }
        )
    return cues


def parse_sidecar_subtitles(video_path: Path, dataset_dir: Path) -> dict[str, Any] | None:
    """Check for same-stem .vtt or .srt subtitle sidecar inside dataset_dir and parse cues."""
    target = Path(video_path)
    root = Path(dataset_dir).resolve()
    for ext, fmt in ((".vtt", "vtt"), (".srt", "srt")):
        candidate = target.with_suffix(ext)
        if not candidate.exists():
            continue
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(root) or not resolved.is_file():
            continue
        try:
            content = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        cues = _parse_subtitle_cues(content)
        full_text = " ".join(cue["text"] for cue in cues).strip()
        rel_path = resolved.relative_to(root).as_posix()
        return {
            "source_path": rel_path,
            "format": fmt,
            "full_text": full_text,
            "cues": cues,
        }
    return None


__all__ = [
    "resolve_safe_media_path",
    "guess_mime_type",
    "compute_file_sha256",
    "build_active_asset_fingerprints",
    "inspect_image_file",
    "parse_mp4_boxes",
    "inspect_video_file",
    "extract_video_frames_jpeg",
    "parse_sidecar_subtitles",
]
