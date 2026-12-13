"""Multi-round structured tool-calling loop built on google-genai 3.9.0."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import os
from pathlib import Path
import re
import time
from typing import Any, Literal, Protocol, runtime_checkable

from stage1_context.llm_service import (
    ensure_complete_finish,
    normalize_finish_reason,
)
from stage1_context.models import (
    DEFAULT_GEMINI_MODEL,
    LLMAPIError,
    LLMConfigurationError,
    LLMRateLimitError,
    LLMResponseFormatError,
    LLMTimeoutError,
)

from .models import (
    Stage2LLMRequest,
    Stage2LLMResponse,
    Stage2ToolLoopLimitError,
    ToolCallTraceEntry,
    ToolExecutionResult,
    ToolMediaAttachment,
)

_ALLOWED_DOTENV_KEYS: frozenset[str] = frozenset(
    {"GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL"}
)
_GOOGLE_API_KEY_RE: re.Pattern[str] = re.compile(r"AIza[0-9A-Za-z_-]{20,}")


@runtime_checkable
class Stage2ToolCallingProvider(Protocol):
    """Provider-agnostic interface for Stage 2 multi-round tool-calling generation."""

    @property
    def provider_name(self) -> str:
        """Return the canonical provider identifier (e.g. 'gemini')."""
        ...

    @property
    def model_name(self) -> str:
        """Return the configured model name."""
        ...

    def run_with_tools(
        self,
        request: Stage2LLMRequest,
        tool_executor: Callable[[str, Any], ToolExecutionResult],
    ) -> Stage2LLMResponse:
        """Execute a multi-round tool-calling session and return the final response."""
        ...


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        raw = getattr(exc, attr, None)
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        if isinstance(raw, str) and raw.isdigit():
            return int(raw)
    return None


def _is_timeout_error(exc: Exception, status_code: int | None) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if status_code in (408, 504):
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
        or "503" in msg_text
        or "UNAVAILABLE" in msg_text
        or "500" in msg_text
        or "INTERNAL" in msg_text
        or "502" in msg_text
        or "504" in msg_text
        or "TEMPORARILY UNAVAILABLE" in msg_text
        or "HIGH DEMAND" in msg_text
    )


def _sanitize_error_message(message: str, secret: str | None) -> str:
    sanitized = message
    if secret and secret in sanitized:
        sanitized = sanitized.replace(secret, "[REDACTED]")
    return _GOOGLE_API_KEY_RE.sub("[REDACTED]", sanitized)


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _accumulate_optional_int(current: int | None, delta: int | None) -> int | None:
    if delta is None:
        return current
    return delta if current is None else current + delta


def _is_visual_mime_type(mime_type: str) -> bool:
    normalized = (mime_type or "").strip().lower()
    return normalized.startswith("image/") or normalized.startswith("video/")


def _extract_function_calls(response: Any) -> list[Any]:
    raw_calls = getattr(response, "function_calls", None)
    if raw_calls:
        return list(raw_calls)
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return []
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None)
    if not parts:
        return []
    extracted: list[Any] = []
    for part in parts:
        fc = getattr(part, "function_call", None)
        if fc is not None:
            extracted.append(fc)
    return extracted


def _extract_final_text(response: Any) -> str | None:
    raw_text = getattr(response, "text", None)
    if isinstance(raw_text, str) and raw_text.strip():
        return raw_text.strip()
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return None
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None)
    if not parts:
        return None
    text_chunks: list[str] = []
    for part in parts:
        if getattr(part, "thought", False):
            continue
        txt = getattr(part, "text", None)
        if isinstance(txt, str) and txt:
            text_chunks.append(txt)
    joined = "".join(text_chunks).strip()
    return joined or None


class GeminiStage2ToolLoopService:
    """Google Gemini multi-round structured tool-calling service using google-genai 3.9.0."""

    _DEFAULT_DOTENV_PATH: Path = Path(__file__).resolve().parents[2] / ".env"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float = 90.0,
        max_retries: int = 3,
        initial_backoff_seconds: float = 1.0,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        dotenv_path: Path | str | None = None,
        load_dotenv_file: bool = True,
    ) -> None:
        if timeout_seconds <= 0:
            raise LLMConfigurationError("timeout_seconds must be positive.")
        if max_retries < 0:
            raise LLMConfigurationError("max_retries must be >= 0.")
        if initial_backoff_seconds < 0:
            raise LLMConfigurationError("initial_backoff_seconds must be >= 0.")

        effective_dotenv_path = self._resolve_dotenv_path(
            dotenv_path=dotenv_path,
            load_dotenv_file=load_dotenv_file,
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
        self._timeout_seconds: float = float(timeout_seconds)
        self._max_retries: int = int(max_retries)
        self._initial_backoff_seconds: float = float(initial_backoff_seconds)
        self._sleep_fn: Callable[[float], None] = sleep_fn
        self._injected_client: Any | None = client
        self._explicit_api_key: str | None = api_key

    def _resolve_dotenv_path(
        self,
        *,
        dotenv_path: Path | str | None,
        load_dotenv_file: bool,
    ) -> Path | None:
        if not load_dotenv_file:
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
        except (OSError, UnicodeDecodeError) as exc:
            raise LLMConfigurationError(
                f"Failed to read .env configuration file at '{effective_dotenv_path}'."
            ) from exc
        cleaned: dict[str, str] = {}
        for key, val in raw_map.items():
            if key is None or val is None:
                continue
            cleaned_key = str(key).strip()
            if cleaned_key in _ALLOWED_DOTENV_KEYS:
                cleaned[cleaned_key] = str(val).strip()
        return cleaned

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model_name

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
                "in your environment or local .env file before running Stage 2 analysis."
            )
        return cleaned

    @staticmethod
    def _import_genai() -> tuple[Any, Any, Any]:
        try:
            from google import genai
            from google.genai import errors as genai_errors, types as genai_types
        except ImportError as exc:
            raise LLMConfigurationError(
                "The 'google-genai' package is not installed. "
                "Install it via `pip install -r code/requirements.txt`."
            ) from exc
        return genai, genai_errors, genai_types

    def _build_client_and_config(
        self,
        request: Stage2LLMRequest,
    ) -> tuple[Any, Any, Any, str | None]:
        effective_timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None and request.timeout_seconds > 0
            else self._timeout_seconds
        )
        genai, _, genai_types = self._import_genai()

        try:
            function_declarations = [
                genai_types.FunctionDeclaration(
                    name=spec.name,
                    description=spec.description,
                    parameters_json_schema=spec.parameters_json_schema,
                )
                for spec in request.tool_specs
            ]
            config = genai_types.GenerateContentConfig(
                system_instruction=request.system_instruction,
                temperature=request.temperature,
                max_output_tokens=request.max_output_tokens,
                tools=[genai_types.Tool(function_declarations=function_declarations)],
                tool_config=genai_types.ToolConfig(
                    function_calling_config=genai_types.FunctionCallingConfig(
                        mode=genai_types.FunctionCallingConfigMode.AUTO,
                    )
                ),
                automatic_function_calling=genai_types.AutomaticFunctionCallingConfig(
                    disable=True
                ),
            )
        except (LLMConfigurationError, LLMAPIError):
            raise
        except Exception as exc:
            safe_msg = _sanitize_error_message(str(exc), self._explicit_api_key)
            raise LLMConfigurationError(
                f"Failed to build Gemini Stage 2 request configuration: {safe_msg}"
            ) from None

        if self._injected_client is not None:
            return self._injected_client, config, genai_types, None

        resolved_key = self._resolve_api_key()
        try:
            http_options = genai_types.HttpOptions(timeout=int(effective_timeout * 1000))
            client = genai.Client(api_key=resolved_key, http_options=http_options)
        except (LLMConfigurationError, LLMAPIError):
            raise
        except Exception as exc:
            status_code = _extract_status_code(exc)
            safe_msg = _sanitize_error_message(str(exc), resolved_key)
            raise LLMAPIError(
                f"Failed to initialize Gemini client for model '{self._model_name}': {safe_msg}",
                status_code=status_code,
            ) from None
        return client, config, genai_types, resolved_key

    def _invoke_with_retry(
        self,
        client: Any,
        *,
        contents: list[Any],
        config: Any,
        resolved_key: str | None,
    ) -> Any:
        attempt = 0
        while True:
            try:
                return client.models.generate_content(
                    model=self._model_name,
                    contents=contents,
                    config=config,
                )
            except (
                LLMConfigurationError,
                LLMRateLimitError,
                LLMTimeoutError,
                LLMAPIError,
                LLMResponseFormatError,
            ):
                raise
            except Exception as exc:
                status_code = _extract_status_code(exc)
                safe_msg = _sanitize_error_message(str(exc), resolved_key)

                if _is_timeout_error(exc, status_code):
                    raise LLMTimeoutError(
                        f"Gemini request timed out for model '{self._model_name}': {safe_msg}"
                    ) from None

                if _is_rate_limit_error(exc, status_code):
                    if attempt < self._max_retries:
                        backoff = self._initial_backoff_seconds * (2**attempt)
                        self._sleep_fn(backoff)
                        attempt += 1
                        continue
                    raise LLMRateLimitError(
                        f"Gemini rate limit exceeded for model '{self._model_name}' "
                        f"after {self._max_retries} retry attempt(s): {safe_msg}"
                    ) from None

                if _is_transient_server_error(exc, status_code):
                    if attempt < self._max_retries:
                        backoff = self._initial_backoff_seconds * (2**attempt)
                        self._sleep_fn(backoff)
                        attempt += 1
                        continue
                    raise LLMAPIError(
                        f"Gemini transient server error for model '{self._model_name}' "
                        f"after {self._max_retries} retry attempt(s): {safe_msg}",
                        status_code=status_code,
                    ) from None

                raise LLMAPIError(
                    f"Gemini API call failed for model '{self._model_name}': {safe_msg}",
                    status_code=status_code,
                ) from None

    def run_with_tools(
        self,
        request: Stage2LLMRequest,
        tool_executor: Callable[[str, Any], ToolExecutionResult],
    ) -> Stage2LLMResponse:
        """Execute a bounded multi-round structured tool-calling session with Gemini."""
        if request.max_tool_rounds < 0:
            raise LLMConfigurationError("max_tool_rounds must be >= 0.")
        if request.max_total_tool_calls < 0:
            raise LLMConfigurationError("max_total_tool_calls must be >= 0.")
        if request.max_consecutive_error_rounds < 1:
            raise LLMConfigurationError("max_consecutive_error_rounds must be >= 1.")
        if (
            isinstance(request.max_session_inline_media_bytes, bool)
            or not isinstance(request.max_session_inline_media_bytes, int)
            or request.max_session_inline_media_bytes <= 0
        ):
            raise LLMConfigurationError(
                "max_session_inline_media_bytes must be a positive integer."
            )

        client, config, genai_types, resolved_key = self._build_client_and_config(request)

        contents: list[Any] = [
            genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text=request.user_prompt)],
            )
        ]

        rounds_completed = 0
        tool_rounds_executed = 0
        total_tool_calls = 0
        consecutive_error_rounds = 0
        cumulative_inline_bytes = 0
        seen_attachment_digests: dict[str, tuple[str, str]] = {}
        trace: list[ToolCallTraceEntry] = []

        agg_input_tokens: int | None = None
        agg_output_tokens: int | None = None
        agg_thoughts_tokens: int | None = None
        agg_tool_use_prompt_tokens: int | None = None
        agg_total_tokens: int | None = None

        while True:
            response = self._invoke_with_retry(
                client,
                contents=contents,
                config=config,
                resolved_key=resolved_key,
            )
            rounds_completed += 1

            usage = getattr(response, "usage_metadata", None)
            round_in = _optional_int(getattr(usage, "prompt_token_count", None))
            round_out = _optional_int(getattr(usage, "candidates_token_count", None))
            round_thoughts = _optional_int(getattr(usage, "thoughts_token_count", None))
            round_tool_prompt = _optional_int(
                getattr(usage, "tool_use_prompt_token_count", None)
            )
            round_total = _optional_int(getattr(usage, "total_token_count", None))

            agg_input_tokens = _accumulate_optional_int(agg_input_tokens, round_in)
            agg_output_tokens = _accumulate_optional_int(agg_output_tokens, round_out)
            agg_thoughts_tokens = _accumulate_optional_int(
                agg_thoughts_tokens, round_thoughts
            )
            agg_tool_use_prompt_tokens = _accumulate_optional_int(
                agg_tool_use_prompt_tokens, round_tool_prompt
            )
            agg_total_tokens = _accumulate_optional_int(agg_total_tokens, round_total)

            finish_reason: str | None = None
            candidates = getattr(response, "candidates", None)
            if candidates and len(candidates) > 0:
                finish_reason = normalize_finish_reason(
                    getattr(candidates[0], "finish_reason", None)
                )

            # Enforce complete finish on EVERY round before inspecting tool calls or text.
            ensure_complete_finish(
                finish_reason,
                model_name=self._model_name,
                input_tokens=round_in,
                output_tokens=round_out,
                thoughts_tokens=round_thoughts,
                total_tokens=round_total,
                max_output_tokens=request.max_output_tokens,
            )

            function_calls = _extract_function_calls(response)
            if not function_calls:
                final_text = _extract_final_text(response)
                if not final_text:
                    raise LLMResponseFormatError(
                        f"Gemini model '{self._model_name}' returned an empty or non-text "
                        f"final response on round {rounds_completed}."
                    )
                return Stage2LLMResponse(
                    text=final_text,
                    model_name=self._model_name,
                    provider_name=self.provider_name,
                    rounds_completed=rounds_completed,
                    tool_call_trace=tuple(trace),
                    input_tokens=agg_input_tokens,
                    output_tokens=agg_output_tokens,
                    thoughts_tokens=agg_thoughts_tokens,
                    tool_use_prompt_tokens=agg_tool_use_prompt_tokens,
                    total_tokens=agg_total_tokens,
                    finish_reason=finish_reason,
                )

            # Bound checks before executing tool round
            if tool_rounds_executed + 1 > request.max_tool_rounds:
                raise Stage2ToolLoopLimitError(
                    f"Stage 2 tool loop exceeded max_tool_rounds={request.max_tool_rounds} "
                    f"on round {rounds_completed}."
                )
            if total_tool_calls + len(function_calls) > request.max_total_tool_calls:
                raise Stage2ToolLoopLimitError(
                    f"Stage 2 tool loop exceeded max_total_tool_calls="
                    f"{request.max_total_tool_calls} (already executed {total_tool_calls}, "
                    f"model requested {len(function_calls)} more on round {rounds_completed})."
                )

            if not candidates or getattr(candidates[0], "content", None) is None:
                raise LLMResponseFormatError(
                    f"Gemini response on round {rounds_completed} contained function_calls "
                    "but no candidate content to preserve in conversation history."
                )

            # Append model content verbatim to preserve Gemini 3.x thought signatures.
            contents.append(candidates[0].content)
            tool_rounds_executed += 1

            response_parts: list[Any] = []
            round_all_errors = True

            for call_idx, fc in enumerate(function_calls):
                call_name = str(getattr(fc, "name", "") or "")
                raw_args = getattr(fc, "args", None)
                call_id = getattr(fc, "id", None)
                call_id_str = str(call_id) if call_id is not None else None

                result = tool_executor(call_name, raw_args)
                total_tool_calls += 1

                if result.status == "ok":
                    round_all_errors = False

                attached_for_call: list[ToolMediaAttachment] = []
                deduplicated_attachments: list[dict[str, Any]] = []
                omitted_attachments: list[dict[str, Any]] = []
                has_deduplicated_visual = False

                for att in result.attachments:
                    digest = hashlib.sha256(att.data).hexdigest()
                    att_size = len(att.data)
                    if digest in seen_attachment_digests:
                        prev_display_name, prev_mime_type = seen_attachment_digests[digest]
                        deduplicated_attachments.append(
                            {
                                "display_name": att.display_name,
                                "already_provided_as": prev_display_name,
                                "byte_size": att_size,
                            }
                        )
                        if _is_visual_mime_type(att.mime_type) or _is_visual_mime_type(
                            prev_mime_type
                        ):
                            has_deduplicated_visual = True
                    elif (
                        cumulative_inline_bytes + att_size
                        > request.max_session_inline_media_bytes
                    ):
                        omitted_attachments.append(
                            {
                                "display_name": att.display_name,
                                "mime_type": att.mime_type,
                                "byte_size": att_size,
                                "reason": "session_inline_media_limit_exceeded",
                            }
                        )
                    else:
                        attached_for_call.append(att)
                        seen_attachment_digests[digest] = (
                            att.display_name,
                            att.mime_type,
                        )
                        cumulative_inline_bytes += att_size

                response_payload = dict(result.to_response_dict())
                response_payload["attachment_count"] = len(attached_for_call)
                response_payload["attachments"] = [
                    {
                        "display_name": att.display_name,
                        "mime_type": att.mime_type,
                        "byte_length": len(att.data),
                    }
                    for att in attached_for_call
                ]

                if deduplicated_attachments or omitted_attachments:
                    response_payload["session_media_budget"] = {
                        "cumulative_attached_bytes": cumulative_inline_bytes,
                        "max_session_inline_media_bytes": request.max_session_inline_media_bytes,
                    }
                    warning_parts: list[str] = []
                    if deduplicated_attachments:
                        response_payload["deduplicated_attachments"] = deduplicated_attachments
                        dedup_names = ", ".join(
                            item["display_name"] for item in deduplicated_attachments
                        )
                        warning_parts.append(
                            f"Skipped {len(deduplicated_attachments)} duplicate inline attachment(s) "
                            f"({dedup_names}) whose identical bytes were already provided earlier "
                            "in this session"
                        )
                    if omitted_attachments:
                        response_payload["omitted_attachments"] = omitted_attachments
                        omitted_names = ", ".join(
                            item["display_name"] for item in omitted_attachments
                        )
                        warning_parts.append(
                            f"Omitted {len(omitted_attachments)} inline attachment(s) "
                            f"({omitted_names}) because attaching them would exceed the session "
                            f"inline media limit ({request.max_session_inline_media_bytes} bytes; "
                            f"currently {cumulative_inline_bytes} bytes attached)"
                        )
                    response_payload["warning"] = "; ".join(warning_parts) + "."

                    if not attached_for_call and isinstance(response_payload.get("data"), dict):
                        response_data = dict(response_payload["data"])
                        response_data["attached_inline"] = False
                        if "media_bytes_attached" in response_data:
                            response_data["media_bytes_attached"] = False
                        if "image_bytes_attached" in response_data:
                            response_data["image_bytes_attached"] = False
                        if "frame_bytes_attached" in response_data:
                            response_data["frame_bytes_attached"] = False
                        if "delivery_mode" in response_data:
                            response_data["delivery_mode"] = "metadata_only"
                        response_payload["data"] = response_data

                trace_args = (
                    dict(raw_args)
                    if isinstance(raw_args, dict)
                    else ({} if raw_args is None else {"_raw": repr(raw_args)})
                )
                error_type = (
                    str(result.error.get("error_type"))
                    if isinstance(result.error, dict) and "error_type" in result.error
                    else None
                )
                has_attached_visual = any(
                    _is_visual_mime_type(att.mime_type) for att in attached_for_call
                )
                visual_mode: Literal[
                    "none", "metadata_only", "pixels_attached", "pixels_deduplicated"
                ]
                assets_metadata_inspected: tuple[str, ...]
                assets_visually_inspected: tuple[str, ...]
                if result.status == "ok" and result.assets_inspected:
                    assets_metadata_inspected = result.assets_inspected
                    if has_attached_visual:
                        visual_mode = "pixels_attached"
                        assets_visually_inspected = result.assets_inspected
                    elif has_deduplicated_visual:
                        visual_mode = "pixels_deduplicated"
                        assets_visually_inspected = result.assets_inspected
                    else:
                        # Includes metadata-only calls and omitted attachments (16 MiB cap exceeded).
                        visual_mode = "metadata_only"
                        assets_visually_inspected = ()
                else:
                    visual_mode = "none"
                    assets_metadata_inspected = ()
                    assets_visually_inspected = ()

                trace.append(
                    ToolCallTraceEntry(
                        round_index=rounds_completed,
                        call_index=call_idx,
                        call_id=call_id_str,
                        tool_name=call_name,
                        arguments=trace_args,
                        status=result.status,
                        error_type=error_type,
                        attachment_count=len(attached_for_call),
                        attachment_mime_types=tuple(
                            att.mime_type for att in attached_for_call
                        ),
                        assets_inspected=result.assets_inspected,
                        assets_metadata_inspected=assets_metadata_inspected,
                        assets_visually_inspected=assets_visually_inspected,
                        visual_inspection_mode=visual_mode,
                        deduplicated_attachment_count=len(deduplicated_attachments),
                        omitted_attachment_count=len(omitted_attachments),
                    )
                )

                attachment_parts = (
                    [
                        genai_types.FunctionResponsePart.from_bytes(
                            data=att.data,
                            mime_type=att.mime_type,
                            display_name=att.display_name,
                        )
                        for att in attached_for_call
                    ]
                    if attached_for_call
                    else None
                )
                response_parts.append(
                    genai_types.Part.from_function_response(
                        name=call_name,
                        response=response_payload,
                        parts=attachment_parts,
                        id=call_id_str,
                    )
                )

            if round_all_errors:
                consecutive_error_rounds += 1
                if consecutive_error_rounds >= request.max_consecutive_error_rounds:
                    raise Stage2ToolLoopLimitError(
                        f"Stage 2 tool loop reached {consecutive_error_rounds} consecutive "
                        f"all-error tool rounds (limit={request.max_consecutive_error_rounds})."
                    )
            else:
                consecutive_error_rounds = 0

            contents.append(genai_types.Content(role="user", parts=response_parts))


__all__ = [
    "Stage2ToolCallingProvider",
    "GeminiStage2ToolLoopService",
]
