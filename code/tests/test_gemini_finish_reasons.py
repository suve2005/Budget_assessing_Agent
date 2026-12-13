"""Tests for Gemini finish-reason handling, usage metadata and incomplete-response guards.

No live calls: a fake google-genai client is injected.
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

CODE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = CODE_DIR.parent / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import initialize_empty_workspace  # noqa: E402
from stage1_context import (  # noqa: E402
    ContextValidator,
    GeminiLLMService,
    LLMAPIError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMResponseFormatError,
    LLMSafetyBlockedError,
    LLMTimeoutError,
    LLMUnexpectedFinishError,
    Stage1ContextPipeline,
)
from stage1_context.llm_service import (  # noqa: E402
    DEFAULT_MAX_OUTPUT_TOKENS,
    MAX_OUTPUT_TOKENS_ENV_VAR,
    Stage1PromptBuilder,
    normalize_finish_reason,
)

SECRET = "AIza-SECRET-KEY-123456"
_TMP: tempfile.TemporaryDirectory[str] | None = None
_PATCHER: Any = None


def setUpModule() -> None:
    global _TMP, _PATCHER
    _TMP = tempfile.TemporaryDirectory()
    _PATCHER = patch.object(
        GeminiLLMService, "_DEFAULT_DOTENV_PATH", Path(_TMP.name) / "nonexistent.env"
    )
    _PATCHER.start()


def tearDownModule() -> None:
    if _PATCHER is not None:
        _PATCHER.stop()
    if _TMP is not None:
        _TMP.cleanup()


class _Reason(Enum):
    STOP = 1
    MAX_TOKENS = 2
    SAFETY = 3
    RECITATION = 4


_UNSET: Any = object()


def _response(
    text: Any = "## Heading\nbody",
    finish: Any = "STOP",
    usage: Any = _UNSET,
    candidates: Any = _UNSET,
) -> SimpleNamespace:
    if usage is _UNSET:
        usage = SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=200,
            thoughts_token_count=300,
            total_token_count=600,
        )
    if candidates is _UNSET:
        candidates = [SimpleNamespace(finish_reason=finish)]
    return SimpleNamespace(text=text, usage_metadata=usage, candidates=candidates)


class _Models:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls += 1
        item = self.outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _service(*outcomes: Any, **kw: Any) -> tuple[GeminiLLMService, _Models]:
    models = _Models(list(outcomes))
    svc = GeminiLLMService(
        client=SimpleNamespace(models=models),
        model_name="fake-model",
        load_dotenv_file=False,
        sleep_fn=lambda _s: None,
        **kw,
    )
    return svc, models


def _req(max_tokens: int = 1234) -> LLMRequest:
    return LLMRequest(
        system_instruction="sys", user_prompt="user", temperature=0.0, max_output_tokens=max_tokens
    )


class FinishReasonTests(unittest.TestCase):
    def test_stop_returns_response(self) -> None:
        svc, _ = _service(_response(finish=_Reason.STOP))
        out = svc.generate(_req())
        self.assertEqual(out.finish_reason, "STOP")
        self.assertEqual(out.text, "## Heading\nbody")

    def test_stop_string_with_prefix_normalized(self) -> None:
        svc, _ = _service(_response(finish="FinishReason.STOP"))
        self.assertEqual(svc.generate(_req()).finish_reason, "STOP")

    def test_max_tokens_variants(self) -> None:
        for finish in (_Reason.MAX_TOKENS, "FinishReason.MAX_TOKENS", "MAX_TOKENS"):
            svc, models = _service(_response(finish=finish, text=None))
            with self.assertRaises(LLMOutputTruncatedError) as ctx:
                svc.generate(_req(1234))
            msg = str(ctx.exception)
            for expected in ("MAX_TOKENS", "prompt_tokens=100", "output_tokens=200",
                             "thoughts_tokens=300", "total_tokens=600", "max_output_tokens=1234"):
                self.assertIn(expected, msg)
            self.assertIsInstance(ctx.exception, LLMResponseFormatError)
            self.assertEqual(models.calls, 1)  # not retried

    def test_max_tokens_with_partial_text_still_raises(self) -> None:
        svc, _ = _service(_response(finish="MAX_TOKENS", text="## partial"))
        with self.assertRaises(LLMOutputTruncatedError):
            svc.generate(_req())

    def test_safety_including_no_text(self) -> None:
        for text in (None, "some text"):
            svc, _ = _service(_response(finish=_Reason.SAFETY, text=text))
            with self.assertRaises(LLMSafetyBlockedError) as ctx:
                svc.generate(_req())
            self.assertIn("SAFETY", str(ctx.exception))
            self.assertNotIn("truncat", str(ctx.exception).lower())

    def test_unexpected_reasons_report_actual_reason(self) -> None:
        for finish, name in ((_Reason.RECITATION, "RECITATION"), ("OTHER", "OTHER"),
                             ("weird_reason", "WEIRD_REASON")):
            svc, _ = _service(_response(finish=finish))
            with self.assertRaises(LLMUnexpectedFinishError) as ctx:
                svc.generate(_req())
            self.assertIn(name, str(ctx.exception))
            self.assertNotIn("truncat", str(ctx.exception).lower())
            self.assertNotIsInstance(ctx.exception, LLMOutputTruncatedError)

    def test_usage_metadata_captured(self) -> None:
        svc, _ = _service(_response())
        out = svc.generate(_req())
        self.assertEqual(
            (out.input_tokens, out.output_tokens, out.thoughts_tokens, out.total_tokens),
            (100, 200, 300, 600),
        )

    def test_missing_optional_metadata(self) -> None:
        for resp in (
            _response(usage=None, candidates=None),
            _response(usage=SimpleNamespace(prompt_token_count=5), candidates=[]),
        ):
            svc, _ = _service(resp)
            out = svc.generate(_req())
            self.assertIsNone(out.finish_reason)
            self.assertIsNone(out.thoughts_tokens)
            self.assertIsNone(out.total_tokens)

    def test_empty_text_on_stop_still_errors(self) -> None:
        svc, _ = _service(_response(text="  ", finish="STOP"))
        with self.assertRaises(LLMResponseFormatError):
            svc.generate(_req())

    def test_normalize(self) -> None:
        self.assertIsNone(normalize_finish_reason(None))
        self.assertEqual(normalize_finish_reason("FinishReason.max_tokens"), "MAX_TOKENS")


class ErrorHandlingRegressionTests(unittest.TestCase):
    def test_rate_limit_retries_then_succeeds(self) -> None:
        err = Exception("429 RESOURCE_EXHAUSTED")
        svc, models = _service(err, _response())
        self.assertEqual(svc.generate(_req()).finish_reason, "STOP")
        self.assertEqual(models.calls, 2)

    def test_rate_limit_exhausted(self) -> None:
        svc, models = _service(*[Exception("429 RESOURCE_EXHAUSTED") for _ in range(2)], max_retries=1)
        with self.assertRaises(LLMRateLimitError):
            svc.generate(_req())
        self.assertEqual(models.calls, 2)

    def test_timeout(self) -> None:
        svc, _ = _service(TimeoutError("deadline"))
        with self.assertRaises(LLMTimeoutError):
            svc.generate(_req())

    def test_api_error_redacts_key(self) -> None:
        svc, _ = _service(Exception(f"boom key={SECRET}"))
        svc2 = GeminiLLMService(
            api_key=SECRET, client=svc._injected_client, load_dotenv_file=False
        )
        with self.assertRaises(LLMAPIError) as ctx:
            svc2.generate(_req())
        self.assertIn("boom", str(ctx.exception))

    def test_finish_errors_do_not_leak_key(self) -> None:
        svc = GeminiLLMService(
            api_key=SECRET,
            client=SimpleNamespace(models=_Models([_response(finish="MAX_TOKENS")])),
            load_dotenv_file=False,
        )
        with self.assertRaises(LLMOutputTruncatedError) as ctx:
            svc.generate(_req())
        self.assertNotIn(SECRET, str(ctx.exception))


class TokenLimitTests(unittest.TestCase):
    def _build(self, builder: Stage1PromptBuilder) -> int:
        with patch.object(Stage1PromptBuilder, "_build_system_instruction", return_value="s"), \
             patch.object(Stage1PromptBuilder, "_build_user_prompt", return_value="u"):
            return builder.build(None, None, foundation=object()).max_output_tokens  # type: ignore[arg-type]

    def test_default_and_overrides(self) -> None:
        with patch.dict("os.environ", {}, clear=False) as env:
            env.pop(MAX_OUTPUT_TOKENS_ENV_VAR, None)
            self.assertEqual(self._build(Stage1PromptBuilder()), DEFAULT_MAX_OUTPUT_TOKENS)
            self.assertEqual(DEFAULT_MAX_OUTPUT_TOKENS, 8192)
            self.assertEqual(self._build(Stage1PromptBuilder(max_output_tokens=9000)), 9000)
            env[MAX_OUTPUT_TOKENS_ENV_VAR] = "12000"
            self.assertEqual(self._build(Stage1PromptBuilder()), 12000)
            env[MAX_OUTPUT_TOKENS_ENV_VAR] = "abc"
            with self.assertRaises(Exception):
                self._build(Stage1PromptBuilder())


class _Provider:
    provider_name = "mock"

    def __init__(self, response: LLMResponse) -> None:
        self.response = response

    def generate(self, request: LLMRequest) -> LLMResponse:
        return self.response


class PipelineGuardTests(unittest.TestCase):
    def _run(self, provider: Any) -> tuple[list[str], Exception | None, int]:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "ws.sqlite"
            contexts = Path(tmp) / "contexts"
            initialize_empty_workspace(db)
            pipeline = Stage1ContextPipeline(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db,
                contexts_dir=contexts,
                llm_provider=provider,
            )
            error: Exception | None = None
            with patch.object(ContextValidator, "validate", autospec=True) as spy:
                try:
                    pipeline.run(generated_at="2026-12-12T10:00:00Z")
                except LLMResponseFormatError as exc:
                    error = exc
                calls = spy.call_count
            files = sorted(p.name for p in contexts.glob("*.md"))
            return files, error, calls

    def test_real_service_truncation_and_safety_skip_validation(self) -> None:
        for finish, exc_type in (("MAX_TOKENS", LLMOutputTruncatedError),
                                 ("SAFETY", LLMSafetyBlockedError)):
            svc, _ = _service(_response(finish=finish))
            files, error, calls = self._run(svc)
            self.assertIsInstance(error, exc_type)
            self.assertEqual(calls, 0)
            self.assertEqual(files, ["GOAL.md", "POLICIES.md"])

    def test_mock_provider_incomplete_hits_defensive_guard(self) -> None:
        resp = LLMResponse(text="## partial", model_name="m", provider_name="mock",
                           finish_reason="FinishReason.MAX_TOKENS")
        files, error, calls = self._run(_Provider(resp))
        self.assertIsInstance(error, LLMOutputTruncatedError)
        self.assertEqual(calls, 0)
        self.assertEqual(files, ["GOAL.md", "POLICIES.md"])


if __name__ == "__main__":
    unittest.main()
