"""Independent verification suite for Stage 2 multi-round Gemini structured tool calling.

Uses fake google-genai SDK clients only (ZERO live network calls, ZERO .env reads).
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

from google.genai import types as genai_types

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import initialize_empty_workspace  # noqa: E402
from stage1_context import (  # noqa: E402
    CampaignBriefProcessor,
    EvidenceRetriever,
    GeminiLLMService,
    LLMAPIError,
    LLMConfigurationError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMResponseFormatError,
    LLMSafetyBlockedError,
    LLMTimeoutError,
    LLMUnexpectedFinishError,
    Stage1ContextPipeline,
)
from stage2_ads import (  # noqa: E402
    STAGE2_TOOL_NAMES,
    GeminiStage2ToolLoopService,
    Stage2LLMRequest,
    Stage2ToolContext,
    Stage2ToolLoopLimitError,
    Stage2ToolRegistry,
    ToolExecutionResult,
)

_SECRET_API_KEY = "AIza-STAGE2-UNIT-TEST-SECRET-987654"
_MODULE_TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
_PATCHERS: list[Any] = []
_CACHED_REGISTRIES: dict[tuple[str, str], Stage2ToolRegistry] = {}


def setUpModule() -> None:
    """Isolate tests from any developer-local <repo_root>/.env file."""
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
    _CACHED_REGISTRIES.clear()
    if _MODULE_TMP_DIR is not None:
        _MODULE_TMP_DIR.cleanup()
        _MODULE_TMP_DIR = None


def _get_registry(campaign_id: str, case_id: str) -> Stage2ToolRegistry:
    key = (campaign_id, case_id)
    if key in _CACHED_REGISTRIES:
        return _CACHED_REGISTRIES[key]
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "ws.sqlite"
        initialize_empty_workspace(db)
        Stage1ContextPipeline(
            dataset_dir=DATASET_DIR,
            workspace_db_path=db,
            contexts_dir=Path(tmp) / "contexts",
        ).populate_only(campaign_id=campaign_id)
        ev = EvidenceRetriever(db).retrieve_case_evidence(case_id)
        brief = CampaignBriefProcessor(db).extract_for_evidence(ev)
    ctx = Stage2ToolContext(
        evidence=ev,
        brief_context=brief,
        stage1_context_markdown=f"# Stage 1 for {case_id}",
        dataset_dir=DATASET_DIR,
    )
    reg = Stage2ToolRegistry(ctx)
    _CACHED_REGISTRIES[key] = reg
    return reg


class _FakeFinishEnum(Enum):
    STOP = 1
    MAX_TOKENS = 2
    SAFETY = 3
    RECITATION = 4
    MALFORMED_FUNCTION_CALL = 5


def _make_usage(
    *,
    prompt: int | None = 100,
    candidates: int | None = 50,
    thoughts: int | None = 20,
    tool_use_prompt: int | None = 0,
    total: int | None = 170,
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
        tool_use_prompt_token_count=tool_use_prompt,
        total_token_count=total,
    )


def _make_tool_call_response(
    calls: list[tuple[str, Any, str | None]],
    *,
    finish_reason: Any = "STOP",
    usage: Any = None,
    thought_text: str | None = None,
    thought_signature: bytes | None = None,
    omit_candidate_content: bool = False,
) -> SimpleNamespace:
    fc_objects = [
        SimpleNamespace(name=name, args=args, id=call_id)
        for name, args, call_id in calls
    ]
    parts: list[Any] = []
    if thought_text is not None or thought_signature is not None:
        parts.append(
            SimpleNamespace(
                thought=True,
                text=thought_text or "internal reasoning",
                thought_signature=thought_signature,
                function_call=None,
            )
        )
    for fc in fc_objects:
        parts.append(
            SimpleNamespace(
                thought=False,
                text=None,
                thought_signature=thought_signature,
                function_call=fc,
            )
        )
    content = None if omit_candidate_content else SimpleNamespace(role="model", parts=parts)
    candidate = SimpleNamespace(finish_reason=finish_reason, content=content)
    return SimpleNamespace(
        text=None,
        function_calls=fc_objects,
        candidates=[candidate],
        usage_metadata=usage if usage is not None else _make_usage(),
    )


def _make_text_response(
    text: str | None,
    *,
    finish_reason: Any = "STOP",
    usage: Any = None,
    candidate_parts: list[Any] | None = None,
) -> SimpleNamespace:
    if candidate_parts is None:
        parts = [SimpleNamespace(thought=False, text=text, function_call=None)] if text is not None else []
    else:
        parts = candidate_parts
    candidate = SimpleNamespace(
        finish_reason=finish_reason,
        content=SimpleNamespace(role="model", parts=parts),
    )
    return SimpleNamespace(
        text=text,
        function_calls=[],
        candidates=[candidate],
        usage_metadata=usage if usage is not None else _make_usage(),
    )


class _RecordingFakeModels:
    """Fake client.models capturing snapshot copies of contents & config on every round."""

    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: list[Any],
        config: Any,
    ) -> Any:
        # Snapshot list structure (preserving element object identity!) for assertions
        self.calls.append(
            {
                "model": model,
                "contents": list(contents),
                "config": config,
            }
        )
        if not self._outcomes:
            raise AssertionError("Unexpected extra generate_content call in test.")
        item = self._outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _make_request(
    registry: Stage2ToolRegistry,
    **overrides: Any,
) -> Stage2LLMRequest:
    params: dict[str, Any] = {
        "system_instruction": "Stage 2 system instruction.",
        "user_prompt": "Stage 2 user prompt.",
        "tool_specs": registry.tool_specs(),
        "temperature": 0.0,
        "max_output_tokens": 4096,
    }
    params.update(overrides)
    return Stage2LLMRequest(**params)


def _make_service(
    outcomes: list[Any],
    *,
    sleep_calls: list[float] | None = None,
    **kwargs: Any,
) -> tuple[GeminiStage2ToolLoopService, _RecordingFakeModels]:
    models = _RecordingFakeModels(outcomes)
    svc = GeminiStage2ToolLoopService(
        client=SimpleNamespace(models=models),
        model_name="gemini-test-stage2",
        load_dotenv_file=False,
        sleep_fn=(lambda s: sleep_calls.append(s)) if sleep_calls is not None else (lambda _s: None),
        **kwargs,
    )
    return svc, models


class TestStage2ToolLoopHappyPaths(unittest.TestCase):
    """Happy-path tool loop execution, multimodal responses, thought preservation, and config."""

    def test_completes_in_one_round_without_calling_tools(self) -> None:
        reg = _get_registry("campaign_01", "case_02")
        svc, models = _make_service(
            [
                _make_text_response(
                    "### Advertisement Overview\nDirect response without tool calls.",
                    finish_reason=_FakeFinishEnum.STOP,
                    usage=_make_usage(prompt=200, candidates=80, thoughts=30, tool_use_prompt=0, total=310),
                )
            ]
        )
        req = _make_request(reg)
        resp = svc.run_with_tools(req, reg.execute)

        self.assertEqual(len(models.calls), 1)
        self.assertEqual(resp.rounds_completed, 1)
        self.assertEqual(resp.tool_call_trace, ())
        self.assertEqual(resp.finish_reason, "STOP")
        self.assertEqual(resp.provider_name, "gemini")
        self.assertEqual(resp.model_name, "gemini-test-stage2")
        self.assertEqual(resp.input_tokens, 200)
        self.assertEqual(resp.output_tokens, 80)
        self.assertEqual(resp.thoughts_tokens, 30)
        self.assertEqual(resp.tool_use_prompt_tokens, 0)
        self.assertEqual(resp.total_tokens, 310)
        self.assertIn("Direct response without tool calls.", resp.text)

    def test_real_genai_types_config_declarations_and_auto_mode(self) -> None:
        reg = _get_registry("campaign_01", "case_02")
        svc, models = _make_service([_make_text_response("Final output text.")])
        req = _make_request(reg, max_output_tokens=6000)

        svc.run_with_tools(req, reg.execute)

        cfg = models.calls[0]["config"]
        self.assertIsInstance(cfg, genai_types.GenerateContentConfig)
        self.assertEqual(cfg.system_instruction, req.system_instruction)
        self.assertEqual(cfg.temperature, 0.0)
        self.assertEqual(cfg.max_output_tokens, 6000)

        self.assertEqual(len(cfg.tools), 1)
        self.assertIsInstance(cfg.tools[0], genai_types.Tool)
        decls = cfg.tools[0].function_declarations
        self.assertEqual(len(decls), 10)
        self.assertEqual(tuple(d.name for d in decls), STAGE2_TOOL_NAMES)
        for decl in decls:
            self.assertIsInstance(decl, genai_types.FunctionDeclaration)
            self.assertIsNotNone(decl.parameters_json_schema)

        self.assertIsInstance(cfg.tool_config, genai_types.ToolConfig)
        self.assertEqual(
            cfg.tool_config.function_calling_config.mode,
            genai_types.FunctionCallingConfigMode.AUTO,
        )
        self.assertIsInstance(
            cfg.automatic_function_calling,
            genai_types.AutomaticFunctionCallingConfig,
        )
        self.assertIs(cfg.automatic_function_calling.disable, True)

    def test_single_tool_round_attaches_multimodal_image_bytes(self) -> None:
        reg = _get_registry("campaign_01", "case_02")
        r1 = _make_tool_call_response(
            [("retrieve_creative_asset", {"asset_id": "ad_01:asset_0"}, "call_img_1")]
        )
        r2 = _make_text_response("Inspected ad_01:asset_0 successfully.")
        svc, models = _make_service([r1, r2])

        resp = svc.run_with_tools(_make_request(reg), reg.execute)

        self.assertEqual(resp.rounds_completed, 2)
        self.assertEqual(len(resp.tool_call_trace), 1)
        entry = resp.tool_call_trace[0]
        self.assertEqual(entry.round_index, 1)
        self.assertEqual(entry.call_index, 0)
        self.assertEqual(entry.call_id, "call_img_1")
        self.assertEqual(entry.tool_name, "retrieve_creative_asset")
        self.assertEqual(entry.status, "ok")
        self.assertEqual(entry.attachment_count, 1)
        self.assertEqual(entry.attachment_mime_types, ("image/jpeg",))
        self.assertEqual(entry.assets_inspected, ("ad_01:asset_0",))

        # Inspect round-2 contents: [user_prompt, model_turn_1, user_function_response_turn]
        round2_contents = models.calls[1]["contents"]
        self.assertEqual(len(round2_contents), 3)
        fr_content = round2_contents[2]
        self.assertEqual(fr_content.role, "user")
        self.assertEqual(len(fr_content.parts), 1)
        fr = fr_content.parts[0].function_response
        self.assertEqual(fr.name, "retrieve_creative_asset")
        self.assertEqual(fr.id, "call_img_1")
        self.assertEqual(fr.response["status"], "ok")
        self.assertEqual(fr.response["attachment_count"], 1)
        self.assertEqual(len(fr.parts), 1)
        inline = fr.parts[0].inline_data
        self.assertEqual(inline.mime_type, "image/jpeg")
        self.assertEqual(inline.display_name, "ad_01_asset_0.jpg")
        self.assertEqual(len(inline.data), 26369)

    def test_multi_round_parallel_calls_video_frames_and_verbatim_thought_signature(self) -> None:
        reg = _get_registry("campaign_03", "case_01")
        r1 = _make_tool_call_response(
            [
                ("get_ad_creative_assets", {"ad_id": "ad_13"}, "c1"),
                ("get_video_segment_metrics", {"ad_id": "ad_13"}, "c2"),
            ],
            thought_text="Need asset list and segment retention metrics first.",
            thought_signature=b"sig_round_1_opaque",
            usage=_make_usage(prompt=100, candidates=40, thoughts=20, tool_use_prompt=0, total=160),
        )
        r2 = _make_tool_call_response(
            [
                (
                    "extract_video_frames",
                    {"asset_id": "ad_13:asset_0", "timestamps_ms": [500, 3500]},
                    "c3",
                ),
                (
                    "get_video_audio",
                    {"asset_id": "ad_13:asset_0", "include_media_bytes": True},
                    "c4",
                ),
            ],
            thought_text="Inspect dropoff frames and container audio.",
            thought_signature=b"sig_round_2_opaque",
            usage=_make_usage(prompt=250, candidates=60, thoughts=30, tool_use_prompt=80, total=420),
        )
        # Round 3 returns response.text=None with a thought part + normal text part to test fallback extraction
        r3 = _make_text_response(
            None,
            candidate_parts=[
                SimpleNamespace(thought=True, text="DO NOT LEAK THIS THOUGHT", function_call=None),
                SimpleNamespace(thought=False, text="Final Stage 2 video synthesis.", function_call=None),
            ],
            usage=_make_usage(prompt=400, candidates=150, thoughts=50, tool_use_prompt=120, total=720),
        )

        svc, models = _make_service([r1, r2, r3])
        resp = svc.run_with_tools(_make_request(reg), reg.execute)

        self.assertEqual(resp.rounds_completed, 3)
        self.assertEqual(resp.text, "Final Stage 2 video synthesis.")
        self.assertNotIn("DO NOT LEAK THIS THOUGHT", resp.text)

        # Cross-round aggregated token usage
        self.assertEqual(resp.input_tokens, 750)
        self.assertEqual(resp.output_tokens, 250)
        self.assertEqual(resp.thoughts_tokens, 100)
        self.assertEqual(resp.tool_use_prompt_tokens, 200)
        self.assertEqual(resp.total_tokens, 1300)

        # Verbatim candidates[0].content object identity preserved across rounds (preserving thought_signature!)
        round3_contents = models.calls[2]["contents"]
        self.assertEqual(len(round3_contents), 5)
        self.assertIs(round3_contents[1], r1.candidates[0].content)
        self.assertIs(round3_contents[3], r2.candidates[0].content)
        self.assertEqual(round3_contents[1].parts[0].thought_signature, b"sig_round_1_opaque")
        self.assertEqual(round3_contents[3].parts[0].thought_signature, b"sig_round_2_opaque")

        # Parallel tool responses in round 1 (2 parts) and multimodal frames + MP4 in round 2 (2 parts)
        self.assertEqual(len(round3_contents[2].parts), 2)
        self.assertEqual(len(round3_contents[4].parts), 2)
        frames_fr = round3_contents[4].parts[0].function_response
        self.assertEqual(frames_fr.name, "extract_video_frames")
        self.assertEqual(len(frames_fr.parts), 2)
        self.assertTrue(all(p.inline_data.mime_type == "image/jpeg" for p in frames_fr.parts))

        audio_fr = round3_contents[4].parts[1].function_response
        self.assertEqual(audio_fr.name, "get_video_audio")
        self.assertEqual(len(audio_fr.parts), 1)
        self.assertEqual(audio_fr.parts[0].inline_data.mime_type, "video/mp4")

        # Trace order and contents
        self.assertEqual(len(resp.tool_call_trace), 4)
        self.assertEqual(
            [e.tool_name for e in resp.tool_call_trace],
            [
                "get_ad_creative_assets",
                "get_video_segment_metrics",
                "extract_video_frames",
                "get_video_audio",
            ],
        )


class TestStage2ToolLoopErrorRecoveryAndBounds(unittest.TestCase):
    """Error recovery from invalid tool calls plus hard round/call/error-streak limits."""

    def test_invalid_tool_requests_return_error_payload_and_model_recovers(self) -> None:
        reg = _get_registry("campaign_03", "case_01")
        r1 = _make_tool_call_response(
            [
                ("unknown_magic_tool", {"x": 1}, "bad_1"),
                ("get_video_metadata", {"asset_id": "ad_17:asset_0"}, "bad_2"),  # JPEG on video tool
                ("get_ad_creative_assets", "not-a-dict", "bad_3"),
            ]
        )
        r2 = _make_tool_call_response(
            [("get_ad_creative_assets", {"ad_id": "ad_13"}, "ok_1")]
        )
        r3 = _make_text_response("Recovered cleanly after structured tool errors.")

        svc, models = _make_service([r1, r2, r3])
        req = _make_request(reg, max_consecutive_error_rounds=2)
        resp = svc.run_with_tools(req, reg.execute)

        self.assertEqual(resp.rounds_completed, 3)
        self.assertEqual(resp.text, "Recovered cleanly after structured tool errors.")
        self.assertEqual([e.status for e in resp.tool_call_trace], ["error", "error", "error", "ok"])
        self.assertEqual(
            [e.error_type for e in resp.tool_call_trace],
            ["unknown_tool", "unsupported_media_type", "invalid_arguments", None],
        )

        # Confirm structured error JSON was fed back to the model in round 2
        r2_fr_parts = models.calls[1]["contents"][2].parts
        self.assertEqual(r2_fr_parts[0].function_response.response["error"]["error_type"], "unknown_tool")
        self.assertEqual(r2_fr_parts[1].function_response.response["error"]["error_type"], "unsupported_media_type")
        self.assertEqual(r2_fr_parts[2].function_response.response["error"]["error_type"], "invalid_arguments")

    def test_max_tool_rounds_limit_enforced(self) -> None:
        reg = _get_registry("campaign_03", "case_01")
        r1 = _make_tool_call_response([("get_ad_creative_assets", {"ad_id": "ad_13"}, "c1")])
        r2 = _make_tool_call_response([("get_ad_creative_assets", {"ad_id": "ad_12"}, "c2")])
        svc, _ = _make_service([r1, r2])

        executed: list[str] = []

        def tracking_exec(name: str, args: Any) -> ToolExecutionResult:
            executed.append(name)
            return reg.execute(name, args)

        with self.assertRaises(Stage2ToolLoopLimitError) as exc_ctx:
            svc.run_with_tools(_make_request(reg, max_tool_rounds=1), tracking_exec)
        self.assertIn("max_tool_rounds=1", str(exc_ctx.exception))
        self.assertEqual(len(executed), 1)  # Round 2 tool never executed

    def test_max_total_tool_calls_limit_enforced(self) -> None:
        reg = _get_registry("campaign_03", "case_01")
        r1 = _make_tool_call_response([("get_ad_creative_assets", {"ad_id": "ad_13"}, "c1")])
        r2 = _make_tool_call_response(
            [
                ("get_ad_creative_assets", {"ad_id": "ad_12"}, "c2"),
                ("get_ad_creative_assets", {"ad_id": "ad_17"}, "c3"),
            ]
        )
        svc, _ = _make_service([r1, r2])

        with self.assertRaises(Stage2ToolLoopLimitError) as exc_ctx:
            svc.run_with_tools(_make_request(reg, max_total_tool_calls=2), reg.execute)
        self.assertIn("max_total_tool_calls=2", str(exc_ctx.exception))

    def test_max_consecutive_error_rounds_limit_enforced(self) -> None:
        reg = _get_registry("campaign_03", "case_01")
        r1 = _make_tool_call_response([("unknown_tool_a", {}, "e1")])
        r2 = _make_tool_call_response([("unknown_tool_b", {}, "e2")])
        svc, _ = _make_service([r1, r2])

        with self.assertRaises(Stage2ToolLoopLimitError) as exc_ctx:
            svc.run_with_tools(_make_request(reg, max_consecutive_error_rounds=2), reg.execute)
        self.assertIn("consecutive", str(exc_ctx.exception))

    def test_consecutive_error_counter_resets_after_mixed_ok_round(self) -> None:
        reg = _get_registry("campaign_03", "case_01")
        r1 = _make_tool_call_response([("unknown_tool_1", {}, "e1")])  # streak -> 1
        r2 = _make_tool_call_response(
            [
                ("unknown_tool_2", {}, "e2"),
                ("get_ad_creative_assets", {"ad_id": "ad_13"}, "ok1"),
            ]
        )  # mixed ok resets streak -> 0
        r3 = _make_tool_call_response([("unknown_tool_3", {}, "e3")])  # streak -> 1 (< 2)
        r4 = _make_text_response("Completed after streak reset.")
        svc, _ = _make_service([r1, r2, r3, r4])

        resp = svc.run_with_tools(
            _make_request(reg, max_consecutive_error_rounds=2),
            reg.execute,
        )
        self.assertEqual(resp.rounds_completed, 4)
        self.assertEqual(resp.text, "Completed after streak reset.")

    def test_invalid_loop_and_service_config_rejected(self) -> None:
        reg = _get_registry("campaign_01", "case_02")
        with self.assertRaises(LLMConfigurationError):
            GeminiStage2ToolLoopService(timeout_seconds=0, load_dotenv_file=False)
        with self.assertRaises(LLMConfigurationError):
            GeminiStage2ToolLoopService(max_retries=-1, load_dotenv_file=False)
        with self.assertRaises(LLMConfigurationError):
            GeminiStage2ToolLoopService(initial_backoff_seconds=-0.5, load_dotenv_file=False)

        svc, _ = _make_service([])
        for bad_kw in (
            {"max_tool_rounds": -1},
            {"max_total_tool_calls": -1},
            {"max_consecutive_error_rounds": 0},
        ):
            with self.subTest(bad_kw=bad_kw):
                with self.assertRaises(LLMConfigurationError):
                    svc.run_with_tools(_make_request(reg, **bad_kw), reg.execute)


class TestStage2FinishReasonsAndProviderErrors(unittest.TestCase):
    """Finish reason enforcement on intermediate & final rounds, retries, timeouts, and redaction."""

    def test_unsuccessful_finish_reasons_caught_on_final_round(self) -> None:
        reg = _get_registry("campaign_01", "case_02")
        cases = (
            (_FakeFinishEnum.MAX_TOKENS, LLMOutputTruncatedError),
            ("FinishReason.MAX_TOKENS", LLMOutputTruncatedError),
            (_FakeFinishEnum.SAFETY, LLMSafetyBlockedError),
            (_FakeFinishEnum.RECITATION, LLMUnexpectedFinishError),
            (_FakeFinishEnum.MALFORMED_FUNCTION_CALL, LLMUnexpectedFinishError),
        )
        for finish, exc_cls in cases:
            with self.subTest(round="final", finish=finish):
                svc, models = _make_service([_make_text_response("partial", finish_reason=finish)])
                with self.assertRaises(exc_cls):
                    svc.run_with_tools(_make_request(reg), reg.execute)
                self.assertEqual(len(models.calls), 1)

    def test_unsuccessful_finish_reasons_caught_on_intermediate_tool_round(self) -> None:
        reg = _get_registry("campaign_01", "case_02")
        cases = (
            ("MAX_TOKENS", LLMOutputTruncatedError),
            ("SAFETY", LLMSafetyBlockedError),
            ("RECITATION", LLMUnexpectedFinishError),
            ("MALFORMED_FUNCTION_CALL", LLMUnexpectedFinishError),
        )
        for finish, exc_cls in cases:
            with self.subTest(round="intermediate", finish=finish):
                tool_called = False

                def guarded_exec(name: str, args: Any) -> ToolExecutionResult:
                    nonlocal tool_called
                    tool_called = True
                    return reg.execute(name, args)

                bad_r1 = _make_tool_call_response(
                    [("get_ad_creative_assets", {"ad_id": "ad_01"}, "c1")],
                    finish_reason=finish,
                )
                svc, _ = _make_service([bad_r1])
                with self.assertRaises(exc_cls):
                    svc.run_with_tools(_make_request(reg), guarded_exec)
                self.assertFalse(tool_called)

    def test_rate_limit_exponential_backoff_retry_recovery_and_exhaustion(self) -> None:
        reg = _get_registry("campaign_01", "case_02")

        class _RateLimitExc(Exception):
            status_code = 429

        # Recovery after 2 transient 429s
        sleeps: list[float] = []
        svc, models = _make_service(
            [
                _RateLimitExc("429 RESOURCE_EXHAUSTED"),
                _RateLimitExc("429 Too Many Requests"),
                _make_text_response("Succeeded after backoff."),
            ],
            sleep_calls=sleeps,
            max_retries=3,
            initial_backoff_seconds=1.0,
        )
        resp = svc.run_with_tools(_make_request(reg), reg.execute)
        self.assertEqual(resp.text, "Succeeded after backoff.")
        self.assertEqual(len(models.calls), 3)
        self.assertEqual(sleeps, [1.0, 2.0])

        # Exhaustion raises LLMRateLimitError
        sleeps_exhaust: list[float] = []
        svc_ex, models_ex = _make_service(
            [_RateLimitExc("429 RESOURCE_EXHAUSTED") for _ in range(3)],
            sleep_calls=sleeps_exhaust,
            max_retries=2,
            initial_backoff_seconds=0.5,
        )
        with self.assertRaises(LLMRateLimitError):
            svc_ex.run_with_tools(_make_request(reg), reg.execute)
        self.assertEqual(len(models_ex.calls), 3)
        self.assertEqual(sleeps_exhaust, [0.5, 1.0])

    def test_timeout_empty_final_text_and_missing_candidate_content(self) -> None:
        reg = _get_registry("campaign_01", "case_02")

        # TimeoutError -> LLMTimeoutError
        svc_t, _ = _make_service([TimeoutError("request timed out")])
        with self.assertRaises(LLMTimeoutError):
            svc_t.run_with_tools(_make_request(reg), reg.execute)

        # Status 504 -> LLMTimeoutError
        class _GatewayTimeout(Exception):
            status_code = 504

        svc_504, _ = _make_service([_GatewayTimeout("DEADLINE_EXCEEDED")])
        with self.assertRaises(LLMTimeoutError):
            svc_504.run_with_tools(_make_request(reg), reg.execute)

        # Empty final text -> LLMResponseFormatError
        svc_empty, _ = _make_service([_make_text_response("   ", finish_reason="STOP")])
        with self.assertRaises(LLMResponseFormatError):
            svc_empty.run_with_tools(_make_request(reg), reg.execute)

        # Function calls without candidate content -> LLMResponseFormatError
        svc_no_content, _ = _make_service(
            [
                _make_tool_call_response(
                    [("get_ad_creative_assets", {"ad_id": "ad_01"}, "c1")],
                    omit_candidate_content=True,
                )
            ]
        )
        with self.assertRaises(LLMResponseFormatError):
            svc_no_content.run_with_tools(_make_request(reg), reg.execute)

    def test_api_error_redacts_secret_and_missing_api_key_raises_config_error(self) -> None:
        reg = _get_registry("campaign_01", "case_02")

        # Missing API key raises LLMConfigurationError without touching network
        with patch.dict("os.environ", {}, clear=True):
            svc_no_key = GeminiStage2ToolLoopService(load_dotenv_file=False)
            with self.assertRaises(LLMConfigurationError) as cfg_exc:
                svc_no_key.run_with_tools(_make_request(reg), reg.execute)
            self.assertIn("GEMINI_API_KEY", str(cfg_exc.exception))

        # API error using real client construction path (mocked google.genai.Client) redacts secret
        fake_models = _RecordingFakeModels(
            [RuntimeError(f"Upstream failure for key={_SECRET_API_KEY} status=500")]
        )
        fake_client = SimpleNamespace(models=fake_models)
        with patch("google.genai.Client", return_value=fake_client) as mock_client_cls:
            svc_secret = GeminiStage2ToolLoopService(
                api_key=_SECRET_API_KEY,
                model_name="gemini-secret-test",
                max_retries=0,
                load_dotenv_file=False,
            )
            with self.assertRaises(LLMAPIError) as api_exc:
                svc_secret.run_with_tools(_make_request(reg), reg.execute)

        mock_client_cls.assert_called_once()
        err_msg = str(api_exc.exception)
        self.assertIn("[REDACTED]", err_msg)
        self.assertNotIn(_SECRET_API_KEY, err_msg)


if __name__ == "__main__":
    unittest.main()
