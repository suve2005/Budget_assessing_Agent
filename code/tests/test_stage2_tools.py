"""Independent verification suite for Stage 2 read-only tools and media utilities.

Tests all 10 Stage 2 tools registered in Stage2ToolRegistry plus media_utils
using dataset/sample_marketing_requests.csv only, with all SQLite workspaces and
synthetic media fixtures isolated inside tempfile.TemporaryDirectory().
Zero live Gemini API calls and zero .env reads.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
from io import BytesIO
import os
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import (  # noqa: E402
    AdMediaAsset,
    VideoSegmentMetricRecord,
    initialize_empty_workspace,
)
from stage1_context import (  # noqa: E402
    CampaignBriefProcessor,
    EvidenceRetriever,
    GeminiLLMService,
    Stage1ContextPipeline,
)
from stage2_ads import (  # noqa: E402
    GREP_SCOPES,
    MAX_INLINE_MEDIA_BYTES,
    MAX_VIDEO_FRAMES,
    STAGE2_TOOL_NAMES,
    GeminiStage2ToolLoopService,
    Stage2ToolContext,
    Stage2ToolError,
    Stage2ToolRegistry,
    guess_mime_type,
    inspect_image_file,
    inspect_video_file,
    parse_mp4_boxes,
    parse_sidecar_subtitles,
    resolve_safe_media_path,
)
import stage2_ads.tools as stage2_tools_module  # noqa: E402

_MODULE_TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
_PATCHERS: list[Any] = []
_CACHED_CONTEXTS: dict[tuple[str, str], Stage2ToolContext] = {}


def setUpModule() -> None:
    """Isolate unit tests from any developer-local <repo_root>/.env file."""
    global _MODULE_TMP_DIR
    _MODULE_TMP_DIR = tempfile.TemporaryDirectory()
    nonexistent_dotenv = Path(_MODULE_TMP_DIR.name) / "nonexistent.env"
    for cls in (GeminiLLMService, GeminiStage2ToolLoopService):
        patcher = patch.object(cls, "_DEFAULT_DOTENV_PATH", nonexistent_dotenv)
        patcher.start()
        _PATCHERS.append(patcher)


def tearDownModule() -> None:
    """Restore patched dotenv paths and clean up temporary directory."""
    global _MODULE_TMP_DIR
    while _PATCHERS:
        _PATCHERS.pop().stop()
    _CACHED_CONTEXTS.clear()
    if _MODULE_TMP_DIR is not None:
        _MODULE_TMP_DIR.cleanup()
        _MODULE_TMP_DIR = None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_sample_tool_context(
    campaign_id: str,
    case_id: str,
    *,
    stage1_markdown: str | None = None,
) -> Stage2ToolContext:
    """Populate a temp workspace for a sample campaign and build Stage2ToolContext."""
    cache_key = (campaign_id, case_id)
    if stage1_markdown is None and cache_key in _CACHED_CONTEXTS:
        return _CACHED_CONTEXTS[cache_key]

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "ws.sqlite"
        initialize_empty_workspace(db_path)
        Stage1ContextPipeline(
            dataset_dir=DATASET_DIR,
            workspace_db_path=db_path,
            contexts_dir=Path(tmp_dir) / "contexts",
        ).populate_only(campaign_id=campaign_id)
        evidence = EvidenceRetriever(db_path).retrieve_case_evidence(case_id)
        brief_ctx = CampaignBriefProcessor(db_path).extract_for_evidence(evidence)

    default_s1 = (
        f"# Case Context: {case_id}\n\n"
        f"## Case Understanding\nSummary for {case_id} under {campaign_id}.\n"
        "Literal regex tokens for grep test: .* and [0-9]+ appear here.\n"
    )
    ctx = Stage2ToolContext(
        evidence=evidence,
        brief_context=brief_ctx,
        stage1_context_markdown=stage1_markdown if stage1_markdown is not None else default_s1,
        dataset_dir=DATASET_DIR,
    )
    if stage1_markdown is None:
        _CACHED_CONTEXTS[cache_key] = ctx
    return ctx


def _build_mp4_box(box_type: str, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type.encode("latin-1")) + payload


def _build_synthetic_mp4(
    *,
    duration_seconds: int = 5,
    include_audio: bool = False,
    include_subtitle: bool = False,
) -> bytes:
    """Construct a minimal valid ISO-BMFF container with moov/mvhd/trak boxes."""
    timescale = 1000
    duration = duration_seconds * timescale
    # mvhd version 0: 1 byte ver, 3 flags, 4 create, 4 mod, 4 timescale, 4 duration + padding
    mvhd_body = struct.pack(">B3sIIII", 0, b"\x00\x00\x00", 0, 0, timescale, duration) + (
        b"\x00" * 80
    )
    moov_children = [_build_mp4_box("mvhd", mvhd_body)]

    def _make_trak(handler: str, fourcc: str, sample_entry_body: bytes) -> bytes:
        # hdlr: ver(1)+flags(3)+pre_defined(4)+handler_type(4)+reserved(12)
        hdlr_body = struct.pack(">I4s4s12s", 0, b"\x00\x00\x00\x00", handler.encode("latin-1"), b"\x00" * 12)
        entry = struct.pack(">I4s", 8 + len(sample_entry_body), fourcc.encode("latin-1")) + sample_entry_body
        # stsd: ver/flags(4) + entry_count(4) + entries
        stsd_body = struct.pack(">II", 0, 1) + entry
        stbl = _build_mp4_box("stbl", _build_mp4_box("stsd", stsd_body))
        minf = _build_mp4_box("minf", stbl)
        mdia = _build_mp4_box("mdia", _build_mp4_box("hdlr", hdlr_body) + minf)
        return _build_mp4_box("trak", mdia)

    moov_children.append(_make_trak("vide", "avc1", b"\x00" * 32))
    if include_audio:
        # AudioSampleEntry body: +16 channelcount=2, +24 samplerate=44100<<16
        audio_body = bytearray(28)
        struct.pack_into(">H", audio_body, 16, 2)
        struct.pack_into(">I", audio_body, 24, 44100 << 16)
        moov_children.append(_make_trak("soun", "mp4a", bytes(audio_body)))
    if include_subtitle:
        moov_children.append(_make_trak("sbtl", "tx3g", b"\x00" * 16))

    ftyp = _build_mp4_box("ftyp", b"isom\x00\x00\x02\x00isommp41")
    moov = _build_mp4_box("moov", b"".join(moov_children))
    return ftyp + moov


class TestStage2ToolRegistrySchemaAndDispatch(unittest.TestCase):
    """Verify all 10 tool declarations, strict schemas, dispatch validation, and read-only safety."""

    def test_all_ten_tools_registered_with_valid_strict_json_schemas(self) -> None:
        ctx = _load_sample_tool_context("campaign_01", "case_02")
        registry = Stage2ToolRegistry(ctx)
        specs = registry.tool_specs()

        self.assertEqual(len(specs), 10)
        self.assertEqual(tuple(spec.name for spec in specs), STAGE2_TOOL_NAMES)

        for spec in specs:
            with self.subTest(tool=spec.name):
                self.assertTrue(spec.description.strip())
                schema = spec.parameters_json_schema
                self.assertEqual(schema.get("type"), "object")
                self.assertIs(schema.get("additionalProperties"), False)
                props = schema.get("properties")
                self.assertIsInstance(props, dict)
                for req_key in schema.get("required", []):
                    self.assertIn(req_key, props)

    def test_unknown_tool_and_malformed_arguments_handled_cleanly(self) -> None:
        ctx = _load_sample_tool_context("campaign_01", "case_02")
        registry = Stage2ToolRegistry(ctx)

        unknown = registry.execute("nonexistent_tool", {"ad_id": "ad_01"})
        self.assertEqual(unknown.status, "error")
        self.assertIsNotNone(unknown.error)
        self.assertEqual(unknown.error["error_type"], "unknown_tool")
        self.assertEqual(unknown.attachments, ())

        # raw_arguments=None normalized to {} (triggers missing required param cleanly)
        none_args = registry.execute("get_ad_creative_assets", None)
        self.assertEqual(none_args.status, "error")
        self.assertEqual(none_args.error["error_type"], "invalid_arguments")

        # Non-dict raw_arguments rejected
        for bad_args in (["ad_01"], "ad_01", 42, True):
            with self.subTest(bad_args=bad_args):
                res = registry.execute("get_ad_creative_assets", bad_args)
                self.assertEqual(res.status, "error")
                self.assertEqual(res.error["error_type"], "invalid_arguments")

        # Unknown parameter rejected
        extra_param = registry.execute(
            "get_ad_creative_assets",
            {"ad_id": "ad_01", "unexpected_flag": True},
        )
        self.assertEqual(extra_param.status, "error")
        self.assertEqual(extra_param.error["error_type"], "invalid_arguments")

    def test_tool_execution_is_strictly_read_only_on_dataset_media(self) -> None:
        jpg_path = DATASET_DIR / "media/ikea/free-kit-family-context-1336231831609815.jpg"
        mp4_path = DATASET_DIR / "media/starbucks/scheduled-pickup-1094349916323568.mp4"
        jpg_before = _sha256_file(jpg_path)
        mp4_before = _sha256_file(mp4_path)

        reg_01 = Stage2ToolRegistry(_load_sample_tool_context("campaign_01", "case_02"))
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))

        self.assertEqual(reg_01.execute("get_image_details", {"asset_id": "ad_01:asset_0", "include_image_bytes": True}).status, "ok")
        self.assertEqual(reg_03.execute("get_video_metadata", {"asset_id": "ad_13:asset_0"}).status, "ok")
        self.assertEqual(reg_03.execute("extract_video_frames", {"asset_id": "ad_13:asset_0", "num_frames": 2}).status, "ok")
        self.assertEqual(reg_03.execute("get_video_audio", {"asset_id": "ad_13:asset_0", "include_media_bytes": True}).status, "ok")

        self.assertEqual(_sha256_file(jpg_path), jpg_before)
        self.assertEqual(_sha256_file(mp4_path), mp4_before)


class TestTool1GetAdCreativeAssets(unittest.TestCase):
    """Independent tests for Tool 1: get_ad_creative_assets."""

    def test_campaign_01_image_ad_assets(self) -> None:
        registry = Stage2ToolRegistry(_load_sample_tool_context("campaign_01", "case_02"))
        res = registry.execute("get_ad_creative_assets", {"ad_id": "ad_01"})
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.data["ad_id"], "ad_01")
        self.assertEqual(res.data["ad_source"], "campaign")
        self.assertFalse(res.data["is_peer_quarantined"])
        self.assertEqual(res.data["brand"], "IKEA")
        self.assertEqual(res.data["asset_count"], 1)
        asset = res.data["assets"][0]
        self.assertEqual(asset["asset_id"], "ad_01:asset_0")
        self.assertEqual(asset["media_type"], "image")
        self.assertEqual(asset["mime_type"], "image/jpeg")
        self.assertTrue(asset["exists_on_disk"])
        self.assertEqual(asset["file_size_bytes"], 26369)
        self.assertIn("ad_01", res.provenance["source_ids"])

    def test_campaign_03_text_only_video_and_quarantined_peer_ads(self) -> None:
        registry = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))

        # Text-only ad_12
        text_res = registry.execute("get_ad_creative_assets", {"ad_id": "ad_12"})
        self.assertEqual(text_res.status, "ok")
        self.assertEqual(text_res.data["asset_count"], 0)
        self.assertEqual(text_res.data["assets"], [])
        self.assertFalse(text_res.data["is_peer_quarantined"])
        self.assertEqual(text_res.data["brand"], "Starbucks")
        self.assertTrue(text_res.data["ad_copy"])

        # Video ad_13
        vid_res = registry.execute("get_ad_creative_assets", {"ad_id": "ad_13"})
        self.assertEqual(vid_res.status, "ok")
        self.assertEqual(vid_res.data["asset_count"], 1)
        self.assertEqual(vid_res.data["assets"][0]["asset_id"], "ad_13:asset_0")
        self.assertEqual(vid_res.data["assets"][0]["media_type"], "video")
        self.assertEqual(vid_res.data["assets"][0]["mime_type"], "video/mp4")
        self.assertEqual(vid_res.data["assets"][0]["file_size_bytes"], 259367)

        # Quarantined peer ad_17
        peer_res = registry.execute("get_ad_creative_assets", {"ad_id": "ad_17"})
        self.assertEqual(peer_res.status, "ok")
        self.assertTrue(peer_res.data["is_peer_quarantined"])
        self.assertEqual(peer_res.data["ad_source"], "peer")
        self.assertEqual(peer_res.data["asset_count"], 1)
        self.assertEqual(peer_res.data["assets"][0]["asset_id"], "ad_17:asset_0")

    def test_campaign_07_multi_slide_carousels(self) -> None:
        registry = Stage2ToolRegistry(_load_sample_tool_context("campaign_07", "case_08"))
        for carousel_ad_id in ("ad_33", "ad_36"):
            with self.subTest(ad_id=carousel_ad_id):
                res = registry.execute("get_ad_creative_assets", {"ad_id": carousel_ad_id})
                self.assertEqual(res.status, "ok")
                self.assertEqual(res.data["asset_count"], 8)
                positions = [a["position"] for a in res.data["assets"]]
                self.assertEqual(positions, list(range(8)))
                self.assertEqual(res.data["assets"][0]["asset_id"], f"{carousel_ad_id}:asset_0")
                self.assertEqual(res.data["assets"][7]["asset_id"], f"{carousel_ad_id}:asset_7")
                self.assertTrue(all(a["exists_on_disk"] for a in res.data["assets"]))

    def test_unknown_or_cross_case_ad_id_rejected(self) -> None:
        registry = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))
        for bad_ad_id in ("ad_999", "ad_01", "ad_33"):
            with self.subTest(ad_id=bad_ad_id):
                res = registry.execute("get_ad_creative_assets", {"ad_id": bad_ad_id})
                self.assertEqual(res.status, "error")
                self.assertEqual(res.error["error_type"], "not_found_in_active_case")


class TestTool2RetrieveCreativeAsset(unittest.TestCase):
    """Independent tests for Tool 2: retrieve_creative_asset."""

    def test_retrieve_jpeg_by_asset_id_and_mp4_by_media_path(self) -> None:
        reg_01 = Stage2ToolRegistry(_load_sample_tool_context("campaign_01", "case_02"))
        jpg_res = reg_01.execute("retrieve_creative_asset", {"asset_id": "ad_01:asset_0"})
        self.assertEqual(jpg_res.status, "ok")
        self.assertEqual(jpg_res.data["delivery_mode"], "inline_bytes")
        self.assertTrue(jpg_res.data["media_bytes_attached"])
        self.assertEqual(jpg_res.data["mime_type"], "image/jpeg")
        self.assertEqual(jpg_res.data["file_size_bytes"], 26369)
        self.assertEqual(jpg_res.assets_inspected, ("ad_01:asset_0",))
        self.assertEqual(len(jpg_res.attachments), 1)
        expected_jpg = (
            DATASET_DIR / "media/ikea/free-kit-family-context-1336231831609815.jpg"
        ).read_bytes()
        self.assertEqual(jpg_res.attachments[0].data, expected_jpg)
        self.assertEqual(jpg_res.attachments[0].mime_type, "image/jpeg")

        # Verify serialized FunctionResponse dict omits raw bytes
        serialized = jpg_res.to_response_dict()
        self.assertEqual(serialized["attachment_count"], 1)
        self.assertEqual(serialized["attachments"][0]["byte_length"], 26369)
        self.assertNotIn("data", serialized["attachments"][0])

        # Retrieve MP4 by media_path: omitting include_media_bytes defaults to metadata_only
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))
        mp4_rel = "media/starbucks/scheduled-pickup-1094349916323568.mp4"
        mp4_meta = reg_03.execute("retrieve_creative_asset", {"media_path": mp4_rel})
        self.assertEqual(mp4_meta.status, "ok")
        self.assertEqual(mp4_meta.data["asset_id"], "ad_13:asset_0")
        self.assertEqual(mp4_meta.data["delivery_mode"], "metadata_only")
        self.assertFalse(mp4_meta.data["media_bytes_attached"])
        self.assertFalse(mp4_meta.data["attached_inline"])
        self.assertEqual(mp4_meta.attachments, ())
        self.assertIn("note", mp4_meta.data)
        self.assertIn("include_media_bytes=true", mp4_meta.data["note"])
        self.assertIn("extract_video_frames", mp4_meta.data["note"])

        # Passing include_media_bytes=True explicitly on the MP4 attaches raw MP4 bytes
        mp4_res = reg_03.execute(
            "retrieve_creative_asset",
            {"media_path": mp4_rel, "include_media_bytes": True},
        )
        self.assertEqual(mp4_res.status, "ok")
        self.assertEqual(mp4_res.data["asset_id"], "ad_13:asset_0")
        self.assertEqual(mp4_res.data["delivery_mode"], "inline_bytes")
        self.assertTrue(mp4_res.data["media_bytes_attached"])
        self.assertTrue(mp4_res.data["attached_inline"])
        self.assertEqual(len(mp4_res.attachments), 1)
        self.assertEqual(mp4_res.attachments[0].mime_type, "video/mp4")
        self.assertEqual(len(mp4_res.attachments[0].data), 259367)

    def test_retrieve_carousel_slide_and_metadata_only_mode(self) -> None:
        reg_07 = Stage2ToolRegistry(_load_sample_tool_context("campaign_07", "case_08"))
        slide_res = reg_07.execute(
            "retrieve_creative_asset",
            {"asset_id": "ad_33:asset_4", "include_media_bytes": False},
        )
        self.assertEqual(slide_res.status, "ok")
        self.assertEqual(slide_res.data["asset_id"], "ad_33:asset_4")
        self.assertEqual(slide_res.data["delivery_mode"], "metadata_only")
        self.assertFalse(slide_res.data["media_bytes_attached"])
        self.assertEqual(slide_res.attachments, ())
        self.assertGreater(slide_res.data["file_size_bytes"], 0)

    def test_retrieve_errors_and_oversized_fallback(self) -> None:
        ctx_03 = _load_sample_tool_context("campaign_03", "case_01")
        reg_03 = Stage2ToolRegistry(ctx_03)

        # Missing locator
        missing_loc = reg_03.execute("retrieve_creative_asset", {})
        self.assertEqual(missing_loc.status, "error")
        self.assertEqual(missing_loc.error["error_type"], "invalid_arguments")

        # Text-only ad has no asset_0
        text_only = reg_03.execute("retrieve_creative_asset", {"asset_id": "ad_12:asset_0"})
        self.assertEqual(text_only.status, "error")
        self.assertEqual(text_only.error["error_type"], "not_found_in_active_case")

        # Existing file in dataset/ that belongs to another campaign is denied
        other_campaign_media = reg_03.execute(
            "retrieve_creative_asset",
            {"media_path": "media/ikea/free-kit-family-context-1336231831609815.jpg"},
        )
        self.assertEqual(other_campaign_media.status, "error")
        self.assertEqual(other_campaign_media.error["error_type"], "not_found_in_active_case")

        # Mismatched asset_id and media_path
        mismatch = reg_03.execute(
            "retrieve_creative_asset",
            {
                "asset_id": "ad_13:asset_0",
                "media_path": "media/dunkin/app-linked-breakfast-bundle-preview-3066598337020872.jpg",
            },
        )
        self.assertEqual(mismatch.status, "error")
        self.assertEqual(mismatch.error["error_type"], "invalid_arguments")

        # Missing file on disk (empty temp dataset_dir)
        with tempfile.TemporaryDirectory() as empty_ds:
            missing_ctx = Stage2ToolContext(
                evidence=ctx_03.evidence,
                brief_context=ctx_03.brief_context,
                stage1_context_markdown=ctx_03.stage1_context_markdown,
                dataset_dir=Path(empty_ds),
            )
            res_missing = Stage2ToolRegistry(missing_ctx).execute(
                "retrieve_creative_asset",
                {"asset_id": "ad_13:asset_0"},
            )
            self.assertEqual(res_missing.status, "error")
            self.assertEqual(res_missing.error["error_type"], "file_not_found")

        # Oversized asset (> inline limit) gracefully degrades to metadata_only + warning
        with patch.object(stage2_tools_module, "MAX_INLINE_MEDIA_BYTES", 1024):
            oversized = reg_03.execute(
                "retrieve_creative_asset",
                {"asset_id": "ad_13:asset_0", "include_media_bytes": True},
            )
            self.assertEqual(oversized.status, "ok")
            self.assertEqual(oversized.data["delivery_mode"], "metadata_only")
            self.assertFalse(oversized.data["media_bytes_attached"])
            self.assertEqual(oversized.attachments, ())
            self.assertIn("exceeds inline attachment limit", oversized.data["warning"])


class TestTool3GetImageDetails(unittest.TestCase):
    """Independent tests for Tool 3: get_image_details."""

    def test_real_jpeg_metadata_and_optional_bytes(self) -> None:
        reg_01 = Stage2ToolRegistry(_load_sample_tool_context("campaign_01", "case_02"))

        meta_only = reg_01.execute("get_image_details", {"asset_id": "ad_01:asset_0"})
        self.assertEqual(meta_only.status, "ok")
        self.assertEqual(meta_only.data["width"], 338)
        self.assertEqual(meta_only.data["height"], 600)
        self.assertEqual(meta_only.data["aspect_ratio"], round(338 / 600, 4))
        self.assertEqual(meta_only.data["orientation"], "portrait")
        self.assertEqual(meta_only.data["image_format"], "JPEG")
        self.assertEqual(meta_only.data["color_mode"], "RGB")
        self.assertEqual(meta_only.data["file_size_bytes"], 26369)
        self.assertFalse(meta_only.data["is_animated"])
        self.assertEqual(meta_only.data["n_frames"], 1)
        self.assertFalse(meta_only.data["image_bytes_attached"])
        self.assertEqual(meta_only.attachments, ())

        with_bytes = reg_01.execute(
            "get_image_details",
            {"asset_id": "ad_01:asset_0", "include_image_bytes": True},
        )
        self.assertEqual(with_bytes.status, "ok")
        self.assertTrue(with_bytes.data["image_bytes_attached"])
        self.assertEqual(len(with_bytes.attachments), 1)
        self.assertEqual(len(with_bytes.attachments[0].data), 26369)
        self.assertEqual(with_bytes.attachments[0].mime_type, "image/jpeg")

    def test_rejects_video_and_handles_corrupt_image(self) -> None:
        ctx_03 = _load_sample_tool_context("campaign_03", "case_01")
        reg_03 = Stage2ToolRegistry(ctx_03)

        vid_err = reg_03.execute("get_image_details", {"asset_id": "ad_13:asset_0"})
        self.assertEqual(vid_err.status, "error")
        self.assertEqual(vid_err.error["error_type"], "unsupported_media_type")

        # Corrupt image fixture in temp dataset_dir
        with tempfile.TemporaryDirectory() as tmp_ds:
            corrupt_rel = "media/dunkin/app-linked-breakfast-bundle-preview-3066598337020872.jpg"
            corrupt_path = Path(tmp_ds) / corrupt_rel
            corrupt_path.parent.mkdir(parents=True, exist_ok=True)
            corrupt_path.write_bytes(b"not-a-valid-jpeg-at-all")

            corrupt_ctx = Stage2ToolContext(
                evidence=ctx_03.evidence,
                brief_context=ctx_03.brief_context,
                stage1_context_markdown=ctx_03.stage1_context_markdown,
                dataset_dir=Path(tmp_ds),
            )
            res = Stage2ToolRegistry(corrupt_ctx).execute(
                "get_image_details",
                {"asset_id": "ad_17:asset_0"},
            )
            self.assertEqual(res.status, "error")
            self.assertEqual(res.error["error_type"], "media_inspection_failed")

    def test_inspect_image_file_orientations_landscape_and_square(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            land = Path(tmp) / "land.png"
            sq = Path(tmp) / "sq.png"
            Image.new("RGB", (400, 200), color=(10, 20, 30)).save(land, format="PNG")
            Image.new("RGB", (250, 250), color=(40, 50, 60)).save(sq, format="PNG")

            land_info = inspect_image_file(land)
            self.assertEqual(land_info["orientation"], "landscape")
            self.assertEqual(land_info["aspect_ratio"], 2.0)
            self.assertEqual(land_info["image_format"], "PNG")

            sq_info = inspect_image_file(sq)
            self.assertEqual(sq_info["orientation"], "square")
            self.assertEqual(sq_info["aspect_ratio"], 1.0)


class TestTool4GetVideoMetadata(unittest.TestCase):
    """Independent tests for Tool 4: get_video_metadata."""

    def test_real_mp4_metadata(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))
        res = reg_03.execute("get_video_metadata", {"asset_id": "ad_13:asset_0"})
        self.assertEqual(res.status, "ok")
        d = res.data
        self.assertEqual(d["width"], 360)
        self.assertEqual(d["height"], 640)
        self.assertEqual(d["orientation"], "portrait")
        self.assertEqual(d["aspect_ratio"], round(360 / 640, 4))
        self.assertEqual(d["fps"], 30.0)
        self.assertEqual(d["frame_count"], 300)
        self.assertEqual(d["duration_seconds"], 10.0)
        self.assertEqual(d["duration_ms"], 10000)
        self.assertEqual(d["file_size_bytes"], 259367)
        self.assertEqual(d["video_codec"], "avc1")
        self.assertTrue(d["has_audio_track"])
        self.assertEqual(d["audio_codec"], "mp4a")
        self.assertEqual(d["audio_channels"], 2)
        self.assertEqual(d["audio_sample_rate_hz"], 48000)
        self.assertFalse(d["has_subtitle_track"])
        self.assertEqual(d["subtitle_track_codecs"], [])
        self.assertEqual(res.assets_inspected, ("ad_13:asset_0",))

    def test_rejects_image_asset(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))
        res = reg_03.execute("get_video_metadata", {"asset_id": "ad_17:asset_0"})
        self.assertEqual(res.status, "error")
        self.assertEqual(res.error["error_type"], "unsupported_media_type")


class TestTool5ExtractVideoFrames(unittest.TestCase):
    """Independent tests for Tool 5: extract_video_frames."""

    def test_timestamps_with_clamping_pil_decode_and_resize(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))
        res = reg_03.execute(
            "extract_video_frames",
            {
                "asset_id": "ad_13:asset_0",
                "timestamps_ms": [500, 3500, 999999],
                "max_width": 240,
            },
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.data["frame_count_extracted"], 3)
        self.assertTrue(res.data["frame_bytes_attached"])
        self.assertEqual(len(res.attachments), 3)

        frames = res.data["frames"]
        self.assertEqual(len(frames), 3)
        self.assertFalse(frames[0]["clamped"])
        self.assertFalse(frames[1]["clamped"])
        self.assertTrue(frames[2]["clamped"])
        self.assertEqual(frames[2]["requested_timestamp_ms"], 999999)
        self.assertLessEqual(frames[2]["actual_timestamp_ms"], res.data["duration_ms"])

        for frame_info, att in zip(frames, res.attachments):
            self.assertEqual(att.mime_type, "image/jpeg")
            self.assertEqual(len(att.data), frame_info["byte_length"])
            with Image.open(BytesIO(att.data)) as img:
                self.assertEqual(img.format, "JPEG")
                self.assertEqual(img.size, (frame_info["width"], frame_info["height"]))
                self.assertEqual(img.width, 240)
                self.assertAlmostEqual(img.width / img.height, 360 / 640, places=2)

    def test_evenly_spaced_num_frames_and_metadata_only(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))
        res = reg_03.execute(
            "extract_video_frames",
            {"asset_id": "ad_13:asset_0", "num_frames": 3},
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.data["frame_count_extracted"], 3)
        self.assertEqual(len(res.attachments), 3)

        meta_only = reg_03.execute(
            "extract_video_frames",
            {
                "asset_id": "ad_13:asset_0",
                "num_frames": 2,
                "include_frame_bytes": False,
            },
        )
        self.assertEqual(meta_only.status, "ok")
        self.assertEqual(meta_only.data["frame_count_extracted"], 2)
        self.assertFalse(meta_only.data["frame_bytes_attached"])
        self.assertEqual(meta_only.attachments, ())

    def test_rejects_image_and_invalid_arguments(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))

        img_err = reg_03.execute("extract_video_frames", {"asset_id": "ad_17:asset_0"})
        self.assertEqual(img_err.status, "error")
        self.assertEqual(img_err.error["error_type"], "unsupported_media_type")

        invalid_cases: list[dict[str, Any]] = [
            {"asset_id": "ad_13:asset_0", "timestamps_ms": [True]},
            {"asset_id": "ad_13:asset_0", "timestamps_ms": [-100]},
            {"asset_id": "ad_13:asset_0", "timestamps_ms": []},
            {"asset_id": "ad_13:asset_0", "timestamps_ms": [0, 100, 200, 300, 400, 500, 600]},
            {"asset_id": "ad_13:asset_0", "timestamps_ms": "500"},
            {"asset_id": "ad_13:asset_0", "num_frames": MAX_VIDEO_FRAMES + 1},
            {"asset_id": "ad_13:asset_0", "num_frames": 0},
            {"asset_id": "ad_13:asset_0", "num_frames": True},
            {"asset_id": "ad_13:asset_0", "max_width": 127},
            {"asset_id": "ad_13:asset_0", "max_width": 2000},
            {"asset_id": "ad_13:asset_0", "max_width": False},
        ]
        for payload in invalid_cases:
            with self.subTest(payload=payload):
                res = reg_03.execute("extract_video_frames", payload)
                self.assertEqual(res.status, "error")
                self.assertEqual(res.error["error_type"], "invalid_arguments")


class TestTool6ExtractVideoTranscript(unittest.TestCase):
    """Independent tests for Tool 6: extract_video_transcript."""

    def test_real_dataset_mp4_honestly_reports_unavailable(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))
        res = reg_03.execute("extract_video_transcript", {"asset_id": "ad_13:asset_0"})
        self.assertEqual(res.status, "ok")
        self.assertFalse(res.data["transcript_available"])
        self.assertIsNone(res.data["transcript_source"])
        self.assertIsNone(res.data["full_text"])
        self.assertEqual(res.data["cues"], [])
        self.assertFalse(res.data["embedded_subtitle_track_present"])
        self.assertEqual(res.data["subtitle_track_codecs"], [])
        self.assertIn("speech-to-text transcription is unavailable", res.data["reason"])

    def test_synthetic_srt_and_vtt_sidecar_parsing(self) -> None:
        ctx_03 = _load_sample_tool_context("campaign_03", "case_01")
        rel_video = "media/starbucks/scheduled-pickup-1094349916323568.mp4"

        # Test .srt sidecar
        with tempfile.TemporaryDirectory() as tmp_ds:
            vid_file = Path(tmp_ds) / rel_video
            vid_file.parent.mkdir(parents=True, exist_ok=True)
            vid_file.write_bytes(_build_synthetic_mp4(include_audio=True, include_subtitle=False))
            vid_file.with_suffix(".srt").write_text(
                "1\n00:00:00,500 --> 00:00:02,250\n<i>Skip the line</i> with scheduled pickup.\n\n"
                "2\n00:00:03,000 --> 00:00:05,500\nOrder ahead in the app.\n",
                encoding="utf-8",
            )
            srt_ctx = Stage2ToolContext(
                evidence=ctx_03.evidence,
                brief_context=ctx_03.brief_context,
                stage1_context_markdown=ctx_03.stage1_context_markdown,
                dataset_dir=Path(tmp_ds),
            )
            srt_res = Stage2ToolRegistry(srt_ctx).execute(
                "extract_video_transcript",
                {"asset_id": "ad_13:asset_0"},
            )
            self.assertEqual(srt_res.status, "ok")
            self.assertTrue(srt_res.data["transcript_available"])
            self.assertEqual(srt_res.data["transcript_source"], "sidecar_subtitle")
            self.assertEqual(srt_res.data["sidecar_format"], "srt")
            self.assertEqual(len(srt_res.data["cues"]), 2)
            self.assertEqual(srt_res.data["cues"][0]["start_ms"], 500)
            self.assertEqual(srt_res.data["cues"][0]["end_ms"], 2250)
            self.assertEqual(srt_res.data["cues"][0]["text"], "Skip the line with scheduled pickup.")
            self.assertEqual(srt_res.data["cues"][1]["start_ms"], 3000)
            self.assertEqual(srt_res.data["cues"][1]["end_ms"], 5500)
            self.assertEqual(
                srt_res.data["full_text"],
                "Skip the line with scheduled pickup. Order ahead in the app.",
            )

        # Test .vtt sidecar (with BOM + NOTE + MM:SS.mmm format)
        with tempfile.TemporaryDirectory() as tmp_ds:
            vid_file = Path(tmp_ds) / rel_video
            vid_file.parent.mkdir(parents=True, exist_ok=True)
            vid_file.write_bytes(_build_synthetic_mp4(include_audio=True, include_subtitle=True))
            vid_file.with_suffix(".vtt").write_text(
                "\ufeffWEBVTT\n\nNOTE internal comment\n\n"
                "00:01.200 --> 00:04.800\n<b>Fresh coffee</b> ready when you arrive.\n",
                encoding="utf-8",
            )
            vtt_ctx = Stage2ToolContext(
                evidence=ctx_03.evidence,
                brief_context=ctx_03.brief_context,
                stage1_context_markdown=ctx_03.stage1_context_markdown,
                dataset_dir=Path(tmp_ds),
            )
            vtt_res = Stage2ToolRegistry(vtt_ctx).execute(
                "extract_video_transcript",
                {"asset_id": "ad_13:asset_0"},
            )
            self.assertEqual(vtt_res.status, "ok")
            self.assertTrue(vtt_res.data["transcript_available"])
            self.assertEqual(vtt_res.data["sidecar_format"], "vtt")
            self.assertTrue(vtt_res.data["embedded_subtitle_track_present"])
            self.assertEqual(vtt_res.data["subtitle_track_codecs"], ["tx3g"])
            self.assertEqual(len(vtt_res.data["cues"]), 1)
            self.assertEqual(vtt_res.data["cues"][0]["start_ms"], 1200)
            self.assertEqual(vtt_res.data["cues"][0]["end_ms"], 4800)
            self.assertEqual(vtt_res.data["cues"][0]["text"], "Fresh coffee ready when you arrive.")

    def test_rejects_image_and_ignores_symlink_escaping_sidecar(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))
        img_err = reg_03.execute("extract_video_transcript", {"asset_id": "ad_17:asset_0"})
        self.assertEqual(img_err.status, "error")
        self.assertEqual(img_err.error["error_type"], "unsupported_media_type")

        with tempfile.TemporaryDirectory() as outer_tmp:
            outside_srt = Path(outer_tmp) / "secret.srt"
            outside_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nSECRET\n", encoding="utf-8")
            ds_root = Path(outer_tmp) / "dataset"
            vid = ds_root / "media" / "clip.mp4"
            vid.parent.mkdir(parents=True, exist_ok=True)
            vid.write_bytes(_build_synthetic_mp4())
            os.symlink(outside_srt, vid.with_suffix(".srt"))

            self.assertIsNone(parse_sidecar_subtitles(vid, ds_root))

        # Embedded subtitle track without sidecar reports honest unavailability
        ctx_03 = _load_sample_tool_context("campaign_03", "case_01")
        with tempfile.TemporaryDirectory() as tmp_ds:
            vid_file = Path(tmp_ds) / "media/starbucks/scheduled-pickup-1094349916323568.mp4"
            vid_file.parent.mkdir(parents=True, exist_ok=True)
            vid_file.write_bytes(_build_synthetic_mp4(include_audio=True, include_subtitle=True))
            emb_ctx = Stage2ToolContext(
                evidence=ctx_03.evidence,
                brief_context=ctx_03.brief_context,
                stage1_context_markdown=ctx_03.stage1_context_markdown,
                dataset_dir=Path(tmp_ds),
            )
            emb_res = Stage2ToolRegistry(emb_ctx).execute(
                "extract_video_transcript",
                {"asset_id": "ad_13:asset_0"},
            )
            self.assertEqual(emb_res.status, "ok")
            self.assertFalse(emb_res.data["transcript_available"])
            self.assertTrue(emb_res.data["embedded_subtitle_track_present"])
            self.assertEqual(emb_res.data["subtitle_track_codecs"], ["tx3g"])
            self.assertIn("offline embedded subtitle decoding", emb_res.data["reason"])


class TestTool7GetVideoAudio(unittest.TestCase):
    """Independent tests for Tool 7: get_video_audio."""

    def test_real_mp4_audio_metadata_only_and_with_container_bytes(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))

        # Default / include_media_bytes=False
        meta_res = reg_03.execute(
            "get_video_audio",
            {"asset_id": "ad_13:asset_0", "include_media_bytes": False},
        )
        self.assertEqual(meta_res.status, "ok")
        self.assertTrue(meta_res.data["has_audio_track"])
        self.assertEqual(meta_res.data["audio_codec"], "mp4a")
        self.assertEqual(meta_res.data["audio_channels"], 2)
        self.assertEqual(meta_res.data["audio_sample_rate_hz"], 48000)
        self.assertFalse(meta_res.data["separate_audio_extraction_available"])
        self.assertEqual(meta_res.data["delivery_mode"], "metadata_only")
        self.assertFalse(meta_res.data["media_bytes_attached"])
        self.assertEqual(meta_res.attachments, ())
        self.assertIn("Separate audio-only extraction is unavailable", meta_res.data["warning"])

        # include_media_bytes=True
        bytes_res = reg_03.execute(
            "get_video_audio",
            {"asset_id": "ad_13:asset_0", "include_media_bytes": True},
        )
        self.assertEqual(bytes_res.status, "ok")
        self.assertTrue(bytes_res.data["has_audio_track"])
        self.assertEqual(bytes_res.data["audio_codec"], "mp4a")
        self.assertFalse(bytes_res.data["separate_audio_extraction_available"])
        self.assertEqual(bytes_res.data["delivery_mode"], "mp4_container_with_audio")
        self.assertTrue(bytes_res.data["media_bytes_attached"])
        self.assertEqual(len(bytes_res.attachments), 1)
        self.assertEqual(bytes_res.attachments[0].mime_type, "video/mp4")
        self.assertEqual(len(bytes_res.attachments[0].data), 259367)

    def test_video_without_audio_track_and_image_rejection(self) -> None:
        ctx_03 = _load_sample_tool_context("campaign_03", "case_01")
        reg_03 = Stage2ToolRegistry(ctx_03)

        img_err = reg_03.execute("get_video_audio", {"asset_id": "ad_17:asset_0"})
        self.assertEqual(img_err.status, "error")
        self.assertEqual(img_err.error["error_type"], "unsupported_media_type")

        with tempfile.TemporaryDirectory() as tmp_ds:
            vid_file = Path(tmp_ds) / "media/starbucks/scheduled-pickup-1094349916323568.mp4"
            vid_file.parent.mkdir(parents=True, exist_ok=True)
            vid_file.write_bytes(_build_synthetic_mp4(include_audio=False))
            silent_ctx = Stage2ToolContext(
                evidence=ctx_03.evidence,
                brief_context=ctx_03.brief_context,
                stage1_context_markdown=ctx_03.stage1_context_markdown,
                dataset_dir=Path(tmp_ds),
            )
            silent_res = Stage2ToolRegistry(silent_ctx).execute(
                "get_video_audio",
                {"asset_id": "ad_13:asset_0", "include_media_bytes": True},
            )
            self.assertEqual(silent_res.status, "ok")
            self.assertFalse(silent_res.data["has_audio_track"])
            self.assertIsNone(silent_res.data["audio_codec"])
            self.assertEqual(silent_res.data["delivery_mode"], "metadata_only")
            self.assertFalse(silent_res.data["media_bytes_attached"])
            self.assertEqual(silent_res.attachments, ())

        # Oversized MP4 container with include_media_bytes=True degrades to metadata_only + warning
        with patch.object(stage2_tools_module, "MAX_INLINE_MEDIA_BYTES", 1024):
            over_audio = reg_03.execute(
                "get_video_audio",
                {"asset_id": "ad_13:asset_0", "include_media_bytes": True},
            )
            self.assertEqual(over_audio.status, "ok")
            self.assertEqual(over_audio.data["delivery_mode"], "metadata_only")
            self.assertFalse(over_audio.data["media_bytes_attached"])
            self.assertEqual(over_audio.attachments, ())
            self.assertIn("exceeds inline limit", over_audio.data["warning"])


class TestTool8GetVideoSegmentMetrics(unittest.TestCase):
    """Independent tests for Tool 8: get_video_segment_metrics."""

    def test_campaign_03_returns_four_segments_with_exact_derived_metrics(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))

        res = reg_03.execute("get_video_segment_metrics", {"ad_id": "ad_13"})
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.data["segment_count"], 4)
        segs = res.data["segments"]
        self.assertEqual(
            [s["segment_report_id"] for s in segs],
            ["video-segment_01", "video-segment_02", "video-segment_471", "video-segment_472"],
        )
        self.assertTrue(all(s["delivery_id"] == "delivery_03" for s in segs))
        self.assertTrue(all(s["reported_on"] == "2026-05-28" for s in segs))

        # Independently verify derived retention, dropoff, CTR, cumulative retention
        s0 = segs[0]
        self.assertEqual(s0["segment_duration_ms"], 3000)
        self.assertEqual(s0["segment_dropoff_count"], 1180 - 690)
        self.assertEqual(s0["segment_retention_rate"], round(690 / 1180, 4))
        self.assertEqual(s0["segment_dropoff_rate"], round((1180 - 690) / 1180, 4))
        self.assertEqual(s0["cta_click_rate_from_start"], round(14 / 1180, 4))
        self.assertEqual(s0["cumulative_retention_from_initial_start"], round(690 / 1180, 4))

        s1 = segs[1]
        self.assertEqual(s1["segment_duration_ms"], 1000)
        self.assertEqual(s1["segment_dropoff_count"], 690 - 580)
        self.assertEqual(s1["segment_retention_rate"], round(580 / 690, 4))
        self.assertEqual(s1["cta_click_rate_from_start"], round(36 / 690, 4))
        self.assertEqual(s1["cumulative_retention_from_initial_start"], round(580 / 1180, 4))

        s3 = segs[3]
        self.assertEqual(s3["cumulative_retention_from_initial_start"], round(375 / 1180, 4))

        # Querying by delivery_id alone returns the same 4 segments
        by_del = reg_03.execute("get_video_segment_metrics", {"delivery_id": "delivery_03"})
        self.assertEqual(by_del.status, "ok")
        self.assertEqual(by_del.data["segment_count"], 4)

    def test_empty_segments_errors_and_synthetic_post_as_of_exclusion(self) -> None:
        reg_01 = Stage2ToolRegistry(_load_sample_tool_context("campaign_01", "case_02"))
        empty_res = reg_01.execute("get_video_segment_metrics", {"ad_id": "ad_01"})
        self.assertEqual(empty_res.status, "ok")
        self.assertEqual(empty_res.data["segment_count"], 0)
        self.assertEqual(empty_res.data["segments"], [])

        ctx_03 = _load_sample_tool_context("campaign_03", "case_01")
        reg_03 = Stage2ToolRegistry(ctx_03)

        # Missing both args
        self.assertEqual(
            reg_03.execute("get_video_segment_metrics", {}).error["error_type"],
            "invalid_arguments",
        )
        # Unknown or sibling-case ad_id / delivery_id / mismatched pair
        for bad_args in (
            {"ad_id": "ad_999"},
            {"ad_id": "ad_01"},
            {"delivery_id": "delivery_999"},
            {"delivery_id": "delivery_05"},
            {"ad_id": "ad_12", "delivery_id": "delivery_03"},
        ):
            with self.subTest(bad_args=bad_args):
                err = reg_03.execute("get_video_segment_metrics", bad_args)
                self.assertEqual(err.status, "error")
                self.assertEqual(err.error["error_type"], "not_found_in_active_case")

        # Synthetic post-as_of video segment (reported_on > 2026-06-05) must be strictly excluded
        future_seg = VideoSegmentMetricRecord(
            segment_report_id="video-segment_FUTURE_999",
            delivery_id="delivery_03",
            segment_start_ms=10005,
            segment_end_ms=12000,
            playbacks_at_start=375,
            playbacks_at_end=300,
            cta_clicks=99,
            reported_on="2026-06-06",
        )
        augmented_evidence = replace(
            ctx_03.evidence,
            direct_video_segments=(*ctx_03.evidence.direct_video_segments, future_seg),
        )
        filtered_ctx = Stage2ToolContext(
            evidence=augmented_evidence,
            brief_context=ctx_03.brief_context,
            stage1_context_markdown=ctx_03.stage1_context_markdown,
            dataset_dir=DATASET_DIR,
        )
        filtered_res = Stage2ToolRegistry(filtered_ctx).execute(
            "get_video_segment_metrics",
            {"ad_id": "ad_13"},
        )
        self.assertEqual(filtered_res.status, "ok")
        self.assertEqual(filtered_res.data["segment_count"], 4)
        returned_ids = {s["segment_report_id"] for s in filtered_res.data["segments"]}
        self.assertNotIn("video-segment_FUTURE_999", returned_ids)


class TestTool9GetAdCreativeSummary(unittest.TestCase):
    """Independent tests for Tool 9: get_ad_creative_summary."""

    def test_valid_ad_returns_honest_unavailable_and_catalog_metadata(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))

        res = reg_03.execute("get_ad_creative_summary", {"ad_id": "ad_13"})
        self.assertEqual(res.status, "ok")
        self.assertFalse(res.data["precomputed_creative_summary_available"])
        self.assertIsNone(res.data["summary_source"])
        meta = res.data["catalog_metadata"]
        self.assertEqual(meta["ad_id"], "ad_13")
        self.assertEqual(meta["cta"], "Install Now")
        self.assertTrue(meta["ad_copy"])
        self.assertEqual(len(meta["media_assets"]), 1)
        self.assertEqual(meta["media_assets"][0]["asset_id"], "ad_13:asset_0")
        self.assertIn("ad_13", res.provenance["source_ids"])

        # Peer ad also marked quarantined
        peer_res = reg_03.execute("get_ad_creative_summary", {"ad_id": "ad_17"})
        self.assertEqual(peer_res.status, "ok")
        self.assertTrue(peer_res.data["is_peer_quarantined"])
        self.assertFalse(peer_res.data["precomputed_creative_summary_available"])

    def test_missing_or_unknown_ad_id_errors(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))
        self.assertEqual(
            reg_03.execute("get_ad_creative_summary", {}).error["error_type"],
            "invalid_arguments",
        )
        self.assertEqual(
            reg_03.execute("get_ad_creative_summary", {"ad_id": "ad_999"}).error["error_type"],
            "not_found_in_active_case",
        )


class TestTool10Grep(unittest.TestCase):
    """Independent tests for Tool 10: grep."""

    def test_literal_matching_not_regex_and_case_sensitivity(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))

        # Literal ".*" matches ONLY the single line in stage1_context containing literal ".*"
        dotstar = reg_03.execute("grep", {"query": ".*"})
        self.assertEqual(dotstar.status, "ok")
        self.assertEqual(dotstar.data["total_matches_found"], 1)
        self.assertEqual(dotstar.data["matches"][0]["scope"], "stage1_context")
        self.assertIn(".*", dotstar.data["matches"][0]["excerpt"])

        # Literal "[0-9]+" matches ONLY the single line containing literal "[0-9]+"
        bracket = reg_03.execute("grep", {"query": "[0-9]+"})
        self.assertEqual(bracket.status, "ok")
        self.assertEqual(bracket.data["total_matches_found"], 1)
        self.assertIn("[0-9]+", bracket.data["matches"][0]["excerpt"])

        # Case sensitivity ("STARBUCKS" in uppercase does not appear in ads; case-insensitive finds it)
        cs_miss = reg_03.execute(
            "grep",
            {"query": "STARBUCKS", "scope": "ads", "case_sensitive": True},
        )
        self.assertEqual(cs_miss.status, "ok")
        self.assertEqual(cs_miss.data["total_matches_found"], 0)

        ci_hit = reg_03.execute(
            "grep",
            {"query": "STARBUCKS", "scope": "ads", "case_sensitive": False},
        )
        self.assertEqual(ci_hit.status, "ok")
        self.assertGreaterEqual(ci_hit.data["total_matches_found"], 2)
        for m in ci_hit.data["matches"]:
            self.assertEqual(m["scope"], "ads")
            self.assertIn("source_id", m)
            self.assertIsInstance(m["line_number"], int)
            self.assertIn("excerpt", m)

    def test_scope_filtering_truncation_validation_and_leak_prevention(self) -> None:
        reg_03 = Stage2ToolRegistry(_load_sample_tool_context("campaign_03", "case_01"))

        # Scope filter restricts matches strictly to requested scope
        ab_res = reg_03.execute("grep", {"query": "ab-test_01", "scope": "ab_tests"})
        self.assertEqual(ab_res.status, "ok")
        self.assertGreaterEqual(ab_res.data["total_matches_found"], 1)
        self.assertTrue(all(m["scope"] == "ab_tests" for m in ab_res.data["matches"]))

        # max_matches truncation
        trunc = reg_03.execute("grep", {"query": "delivery_", "max_matches": 2})
        self.assertEqual(trunc.status, "ok")
        self.assertTrue(trunc.data["truncated"])
        self.assertEqual(len(trunc.data["matches"]), 2)
        self.assertGreater(trunc.data["total_matches_found"], 2)

        # Invalid queries & scopes
        for bad_args in (
            {"query": ""},
            {"query": "   "},
            {"query": "x" * 201},
            {"query": "ad_13", "scope": "nonexistent_scope"},
            {"query": "ad_13", "max_matches": 0},
            {"query": "ad_13", "max_matches": 101},
            {"query": "ad_13", "case_sensitive": "yes"},
        ):
            with self.subTest(bad_args=bad_args):
                err = reg_03.execute("grep", bad_args)
                self.assertEqual(err.status, "error")
                self.assertEqual(err.error["error_type"], "invalid_arguments")

        # Never matches .env variables, sibling cases, or post-as_of records
        for forbidden in ("GEMINI_API_KEY", "case_04", "case_34", "secondary-report_05"):
            with self.subTest(forbidden=forbidden):
                res = reg_03.execute("grep", {"query": forbidden, "case_sensitive": False})
                self.assertEqual(res.status, "ok")
                self.assertEqual(res.data["total_matches_found"], 0)

        # Verify all GREP_SCOPES are accepted
        for scope in GREP_SCOPES:
            res = reg_03.execute("grep", {"query": "ad", "scope": scope, "case_sensitive": False})
            self.assertEqual(res.status, "ok")


class TestSecurityAndMediaUtils(unittest.TestCase):
    """Security boundary tests (path traversal, symlink escape) and media_utils helpers."""

    def test_path_traversal_and_absolute_paths_denied(self) -> None:
        reg_01 = Stage2ToolRegistry(_load_sample_tool_context("campaign_01", "case_02"))
        traversal_paths = (
            "../.env",
            "/etc/passwd",
            "media/../../.env",
            "media/ikea/../../../.env",
            "C:\\Windows\\System32\\drivers\\etc\\hosts",
            "media/ikea/file\x00.jpg",
        )
        for bad_path in traversal_paths:
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(Stage2ToolError) as exc_ctx:
                    resolve_safe_media_path(DATASET_DIR, bad_path)
                self.assertEqual(exc_ctx.exception.error_type, "path_traversal_denied")

                res = reg_01.execute("retrieve_creative_asset", {"media_path": bad_path})
                self.assertEqual(res.status, "error")
                self.assertEqual(res.error["error_type"], "path_traversal_denied")

    def test_symlink_escape_outside_dataset_dir_denied(self) -> None:
        ctx_01 = _load_sample_tool_context("campaign_01", "case_02")
        with tempfile.TemporaryDirectory() as outer_dir:
            outside_secret = Path(outer_dir) / "outside_secret.txt"
            outside_secret.write_text("TOP_SECRET_DATA", encoding="utf-8")

            ds_root = Path(outer_dir) / "dataset_sandbox"
            link_rel = "media/ikea/free-kit-family-context-1336231831609815.jpg"
            link_path = ds_root / link_rel
            link_path.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(outside_secret, link_path)

            with self.assertRaises(Stage2ToolError) as exc_ctx:
                resolve_safe_media_path(ds_root, link_rel)
            self.assertEqual(exc_ctx.exception.error_type, "path_traversal_denied")

            sandbox_ctx = Stage2ToolContext(
                evidence=ctx_01.evidence,
                brief_context=ctx_01.brief_context,
                stage1_context_markdown=ctx_01.stage1_context_markdown,
                dataset_dir=ds_root,
            )
            res = Stage2ToolRegistry(sandbox_ctx).execute(
                "retrieve_creative_asset",
                {"asset_id": "ad_01:asset_0"},
            )
            self.assertEqual(res.status, "error")
            self.assertEqual(res.error["error_type"], "path_traversal_denied")

    def test_guess_mime_type_and_parse_mp4_boxes(self) -> None:
        self.assertEqual(guess_mime_type(".jpg"), "image/jpeg")
        self.assertEqual(guess_mime_type("JPEG"), "image/jpeg")
        self.assertEqual(guess_mime_type(".png"), "image/png")
        self.assertEqual(guess_mime_type(".mp4"), "video/mp4")
        self.assertEqual(guess_mime_type(".unknown"), "application/octet-stream")

        with tempfile.TemporaryDirectory() as tmp:
            syn_mp4 = Path(tmp) / "syn.mp4"
            syn_mp4.write_bytes(
                _build_synthetic_mp4(duration_seconds=7, include_audio=True, include_subtitle=True)
            )
            parsed = parse_mp4_boxes(syn_mp4)
            self.assertEqual(parsed["mvhd_duration_seconds"], 7.0)
            self.assertEqual(parsed["video_codecs"], ["avc1"])
            self.assertTrue(parsed["has_audio_track"])
            self.assertEqual(parsed["audio_codecs"], ["mp4a"])
            self.assertEqual(parsed["audio_channels"], 2)
            self.assertEqual(parsed["audio_sample_rate_hz"], 44100)
            self.assertTrue(parsed["has_subtitle_track"])
            self.assertEqual(parsed["subtitle_track_codecs"], ["tx3g"])

            # Non-existent video file raises file_not_found
            with self.assertRaises(Stage2ToolError) as missing_exc:
                inspect_video_file(Path(tmp) / "missing.mp4")
            self.assertEqual(missing_exc.exception.error_type, "file_not_found")


if __name__ == "__main__":
    unittest.main()
