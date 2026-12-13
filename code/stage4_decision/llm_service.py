"""Stage 4 Final Investment Decision LLM service.

Single-turn text/JSON generation wrapper around google-genai (Gemini),
with allowlisted .env loading, complete finish_reason differentiation,
secret redaction, response_mime_type support, and exponential backoff +
jitter retries on transient 429 and 5xx server errors.
"""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Protocol, runtime_checkable

from stage1_context.llm_service import (
    ensure_complete_finish,
    normalize_finish_reason,
)
from stage1_context.models import (
    DEFAULT_GEMINI_MODEL,
    LLMAPIError,
    LLMConfigurationError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMResponseFormatError,
    LLMSafetyBlockedError,
    LLMTimeoutError,
    LLMUnexpectedFinishError,
)
from stage4_decision.models import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_STAGE4_MAX_OUTPUT_TOKENS_ENV_VAR,
    Stage4LLMRequest,
    Stage4LLMResponse,
)

_ALLOWED_DOTENV_KEYS: frozenset[str] = frozenset(
    {"GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL"}
)
_GEMINI_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{20,}")


def sanitize_secret_text(message: str, secret: str | None = None) -> str:
    """Redact any explicit API key or Gemini key-like token from error text."""
    sanitized = message
    if secret and secret in sanitized:
        sanitized = sanitized.replace(secret, "[REDACTED]")
    sanitized = _GEMINI_KEY_PATTERN.sub("[REDACTED]", sanitized)
    return sanitized


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        raw = getattr(exc, attr, None)
        if isinstance(raw, int):
            return raw
        if isinstance(raw, str) and raw.isdigit():
            return int(raw)
    return None


def _is_timeout_error(exc: Exception, status_code: int | None) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if status_code == 408:
        return True
    status_text = str(getattr(exc, "status", "") or "").upper()
    msg_text = str(exc).upper()
    exc_name = type(exc).__name__.upper()
    return (
        "DEADLINE_EXCEEDED" in status_text
        or "DEADLINE_EXCEEDED" in msg_text
        or "TIMED OUT" in msg_text
        or "TIMEOUT" in exc_name
    )


def _is_rate_limit_error(exc: Exception, status_code: int | None) -> bool:
    if status_code == 429:
        return True
    status_text = str(getattr(exc, "status", "") or "").upper()
    msg_text = str(exc).upper()
    return (
        "RESOURCE_EXHAUSTED" in status_text
        or "RESOURCE_EXHAUSTED" in msg_text
        or "RATE LIMIT" in msg_text
        or "TOO MANY REQUESTS" in msg_text
    )


def _is_transient_server_error(exc: Exception, status_code: int | None) -> bool:
    if status_code in (500, 502, 503, 504):
        return True
    status_text = str(getattr(exc, "status", "") or "").upper()
    msg_text = str(exc).upper()
    return (
        "UNAVAILABLE" in status_text
        or "INTERNAL" in status_text
        or "500" in msg_text
        or "502" in msg_text
        or "503" in msg_text
        or "504" in msg_text
        or "UNAVAILABLE" in msg_text
        or "INTERNAL" in msg_text
        or "TEMPORARILY UNAVAILABLE" in msg_text
        or "HIGH DEMAND" in msg_text
    )


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


@runtime_checkable
class Stage4LLMProvider(Protocol):
    """Provider-agnostic interface for Stage 4 LLM JSON/text generation."""

    @property
    def provider_name(self) -> str:
        """Return canonical provider identifier (e.g. 'gemini')."""
        ...

    @property
    def model_name(self) -> str:
        """Return configured model identifier."""
        ...

    def generate(self, request: Stage4LLMRequest) -> Stage4LLMResponse:
        """Execute a Stage 4 generation request and return the response."""
        ...


class GeminiStage4Service:
    """Gemini text/JSON generation service for Stage 4 Final Investment Decision."""

    _DEFAULT_DOTENV_PATH: Path = Path(__file__).resolve().parents[2] / ".env"

    def __init__(
        self,
        *,
        model_name: str | None = None,
        dotenv_path: Path | str | None = None,
        load_dotenv: bool = True,
        api_key: str | None = None,
        timeout_seconds: float | None = 120.0,
        max_retries: int = 4,
        backoff_seconds: float = 2.0,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise LLMConfigurationError("timeout_seconds must be positive.")
        if max_retries < 0:
            raise LLMConfigurationError("max_retries must be >= 0.")
        if backoff_seconds < 0:
            raise LLMConfigurationError("backoff_seconds must be >= 0.")

        effective_dotenv_path = self._resolve_dotenv_path(
            dotenv_path=dotenv_path,
            load_dotenv=load_dotenv,
        )
        self._dotenv_path: Path | None = effective_dotenv_path
        self._dotenv_vars: dict[str, str] = self._load_dotenv_vars(effective_dotenv_path)

        resolved_model = (
            (model_name or "").strip()
            or (os.environ.get("GEMINI_MODEL") or "").strip()
            or (self._dotenv_vars.get("GEMINI_MODEL") or "").strip()
            or DEFAULT_GEMINI_MODEL
        )
        self._model_name: str = resolved_model
        self._explicit_api_key: str | None = api_key
        self._timeout_seconds: float = (
            float(timeout_seconds) if timeout_seconds is not None else 120.0
        )
        self._max_retries: int = int(max_retries)
        self._backoff_seconds: float = float(backoff_seconds)
        self._injected_client: Any | None = client
        self._sleep_fn: Callable[[float], None] = sleep_fn
        self._jitter_fn: Callable[[float, float], float] = jitter_fn

    @property
    def provider_name(self) -> str:
        """Return canonical provider name."""
        return "gemini"

    @property
    def model_name(self) -> str:
        """Return configured Gemini model identifier."""
        return self._model_name

    def _resolve_dotenv_path(
        self,
        *,
        dotenv_path: Path | str | None,
        load_dotenv: bool,
    ) -> Path | None:
        if not load_dotenv:
            return None
        if dotenv_path is not None:
            return Path(dotenv_path)
        if os.environ.get("STAGE1_LOAD_DOTENV", "").strip().lower() in {
            "0",
            "false",
            "no",
        }:
            return None
        if "STAGE1_DOTENV_PATH" in os.environ:
            raw = os.environ["STAGE1_DOTENV_PATH"].strip()
            return Path(raw) if raw else None
        return self._DEFAULT_DOTENV_PATH

    @staticmethod
    def _import_dotenv_values() -> Callable[..., dict[str, str | None]]:
        try:
            from dotenv import dotenv_values
        except ImportError as exc:
            raise LLMConfigurationError(
                "The 'python-dotenv' package is not installed. "
                "Install it via `pip install -r code/requirements.txt`."
            ) from exc
        return dotenv_values

    @classmethod
    def _load_dotenv_vars(cls, effective_dotenv_path: Path | None) -> dict[str, str]:
        if effective_dotenv_path is None or not effective_dotenv_path.is_file():
            return {}
        dotenv_values_fn = cls._import_dotenv_values()
        try:
            raw_map = dotenv_values_fn(effective_dotenv_path)
        except (OSError, UnicodeDecodeError):
            raise LLMConfigurationError(
                f"Failed to read .env configuration file at '{effective_dotenv_path}'."
            ) from None
        cleaned: dict[str, str] = {}
        for key, val in raw_map.items():
            if key is None or val is None:
                continue
            cleaned_key = str(key).strip()
            if cleaned_key in _ALLOWED_DOTENV_KEYS:
                cleaned[cleaned_key] = str(val).strip()
        return cleaned

    def _resolve_api_key(self) -> str:
        if self._explicit_api_key is not None:
            cleaned = self._explicit_api_key.strip()
        else:
            cleaned = (
                (os.environ.get("GEMINI_API_KEY") or "").strip()
                or (os.environ.get("GOOGLE_API_KEY") or "").strip()
                or (self._dotenv_vars.get("GEMINI_API_KEY") or "").strip()
                or (self._dotenv_vars.get("GOOGLE_API_KEY") or "").strip()
            )
        if not cleaned:
            raise LLMConfigurationError(
                "Gemini API key is not configured. Set GEMINI_API_KEY (or GOOGLE_API_KEY) "
                "in your environment or local .env file before running Stage 4 decision synthesis."
            )
        return cleaned

    @staticmethod
    def _import_genai() -> tuple[Any, Any]:
        try:
            from google import genai
            from google.genai import types as genai_types
        except ImportError as exc:
            raise LLMConfigurationError(
                "The 'google-genai' package is not installed. "
                "Install it via `pip install -r code/requirements.txt`."
            ) from exc
        return genai, genai_types

    @staticmethod
    def _resolve_max_output_tokens(
        request_max: int | None,
        env_var_value: str | None,
    ) -> int:
        if request_max is not None:
            if request_max <= 0:
                raise LLMConfigurationError("max_output_tokens must be positive.")
            return request_max
        raw = (env_var_value or "").strip()
        if raw:
            try:
                val = int(raw)
            except ValueError:
                raise LLMConfigurationError(
                    f"{DEFAULT_STAGE4_MAX_OUTPUT_TOKENS_ENV_VAR} must be a positive integer."
                ) from None
            if val <= 0:
                raise LLMConfigurationError(
                    f"{DEFAULT_STAGE4_MAX_OUTPUT_TOKENS_ENV_VAR} must be a positive integer."
                )
            return val
        return DEFAULT_MAX_OUTPUT_TOKENS

    def _build_client_and_config(
        self,
        request: Stage4LLMRequest,
        max_output_tokens: int,
    ) -> tuple[Any, Any, str | None]:
        effective_timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None and request.timeout_seconds > 0
            else self._timeout_seconds
        )
        config_kwargs: dict[str, Any] = {
            "system_instruction": request.system_instruction,
            "temperature": request.temperature,
            "max_output_tokens": max_output_tokens,
        }
        if request.response_mime_type:
            config_kwargs["response_mime_type"] = request.response_mime_type

        if self._injected_client is not None:
            try:
                _, genai_types = self._import_genai()
                config: Any = genai_types.GenerateContentConfig(**config_kwargs)
            except LLMConfigurationError:
                config = dict(config_kwargs)
            return self._injected_client, config, None

        resolved_key = self._resolve_api_key()
        genai, genai_types = self._import_genai()
        http_options = genai_types.HttpOptions(timeout=int(effective_timeout * 1000))
        client = genai.Client(api_key=resolved_key, http_options=http_options)
        config = genai_types.GenerateContentConfig(**config_kwargs)
        return client, config, resolved_key

    def _compute_backoff(self, attempt: int) -> float:
        base = self._backoff_seconds * (2**attempt)
        if base <= 0:
            return 0.0
        jitter = self._jitter_fn(0.0, min(1.0, base * 0.25))
        return base + max(0.0, float(jitter))

    def generate(self, request: Stage4LLMRequest) -> Stage4LLMResponse:
        """Execute single-turn Stage 4 generation with transient retries and finish checks."""
        max_output_tokens = self._resolve_max_output_tokens(
            request.max_output_tokens,
            os.environ.get(DEFAULT_STAGE4_MAX_OUTPUT_TOKENS_ENV_VAR),
        )
        client, config, resolved_key = self._build_client_and_config(
            request, max_output_tokens
        )

        attempt = 0
        while True:
            try:
                response = client.models.generate_content(
                    model=self._model_name,
                    contents=request.user_prompt,
                    config=config,
                )
                break
            except (
                LLMConfigurationError,
                LLMRateLimitError,
                LLMTimeoutError,
                LLMAPIError,
                LLMResponseFormatError,
                LLMOutputTruncatedError,
                LLMSafetyBlockedError,
                LLMUnexpectedFinishError,
            ):
                raise
            except Exception as exc:
                status_code = _extract_status_code(exc)
                safe_msg = sanitize_secret_text(str(exc), resolved_key)

                if _is_rate_limit_error(exc, status_code):
                    if attempt < self._max_retries:
                        self._sleep_fn(self._compute_backoff(attempt))
                        attempt += 1
                        continue
                    raise LLMRateLimitError(
                        f"Gemini rate limit exceeded for model '{self._model_name}' "
                        f"after {self._max_retries} retry attempt(s): {safe_msg}"
                    ) from None

                if _is_transient_server_error(exc, status_code):
                    if attempt < self._max_retries:
                        self._sleep_fn(self._compute_backoff(attempt))
                        attempt += 1
                        continue
                    raise LLMAPIError(
                        f"Gemini transient server error for model '{self._model_name}' "
                        f"after {self._max_retries} retry attempt(s): {safe_msg}",
                        status_code=status_code,
                    ) from None

                if _is_timeout_error(exc, status_code):
                    raise LLMTimeoutError(
                        f"Gemini request timed out for model '{self._model_name}': {safe_msg}"
                    ) from None

                raise LLMAPIError(
                    f"Gemini API call failed for model '{self._model_name}': {safe_msg}",
                    status_code=status_code,
                ) from None

        usage = getattr(response, "usage_metadata", None)
        input_tokens = _optional_int(getattr(usage, "prompt_token_count", None))
        output_tokens = _optional_int(getattr(usage, "candidates_token_count", None))
        thoughts_tokens = _optional_int(getattr(usage, "thoughts_token_count", None))
        total_tokens = _optional_int(getattr(usage, "total_token_count", None))

        finish_reason: str | None = None
        candidates = getattr(response, "candidates", None)
        if candidates and len(candidates) > 0:
            finish_reason = normalize_finish_reason(
                getattr(candidates[0], "finish_reason", None)
            )

        ensure_complete_finish(
            finish_reason,
            model_name=self._model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thoughts_tokens=thoughts_tokens,
            total_tokens=total_tokens,
            max_output_tokens=max_output_tokens,
        )

        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise LLMResponseFormatError(
                f"Gemini model '{self._model_name}' returned an empty or non-text response."
            )

        return Stage4LLMResponse(
            text=raw_text.strip(),
            model_name=self._model_name,
            provider_name=self.provider_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
            thoughts_tokens=thoughts_tokens,
        )


__all__ = [
    "Stage4LLMProvider",
    "GeminiStage4Service",
    "sanitize_secret_text",
]
