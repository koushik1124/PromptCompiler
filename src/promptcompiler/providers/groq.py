import asyncio
import json
import re
import secrets
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx
from pydantic import BaseModel, ValidationError

from ..config import Settings
from .base import (
    AuthenticationError,
    Completion,
    GenerationOptions,
    InvalidOutput,
    InvalidRequestError,
    ModelUnavailableError,
    ProviderError,
    ProviderServerError,
    ProviderTimeout,
    RateLimitError,
    TransportError,
    Unavailable,
    UnknownProviderError,
    Usage,
)
from .capabilities import resolve_model_profile, validate_options_against_profile

RATE_LIMIT_HEADER_NAMES = (
    "retry-after",
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
)

MODEL_UNAVAILABLE_CODES = frozenset(
    {"model_not_found", "model_decommissioned", "model_unavailable"}
)


class Message(BaseModel):
    content: str


class Choice(BaseModel):
    message: Message
    finish_reason: str | None = None


class Envelope(BaseModel):
    choices: list[Choice]
    usage: dict[str, object] | None = None


def _default_jitter(upper: float) -> float:
    if upper <= 0:
        return 0.0
    return (secrets.randbelow(1000) / 1000.0) * upper


def _sanitize(text: str, key: str) -> str:
    cleaned = text.replace(key, "[REDACTED]") if key else text
    return " ".join(cleaned.split())[:120]


def _extract_rate_limit_headers(headers: httpx.Headers, key: str) -> dict[str, str]:
    captured: dict[str, str] = {}
    for name in RATE_LIMIT_HEADER_NAMES:
        val = headers.get(name)
        if val is not None:
            captured[name] = _sanitize(val, key)
    return captured


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return None


def _extract_provider_error_info(
    response: httpx.Response, key: str
) -> tuple[str | None, str]:
    try:
        payload = json.loads(response.content)
    except (ValueError, UnicodeDecodeError):
        return None, ""
    if not isinstance(payload, dict):
        return None, ""
    err = payload.get("error")
    if not isinstance(err, dict):
        return None, ""
    raw_code = err.get("code") or err.get("type")
    code = (
        raw_code
        if isinstance(raw_code, str)
        and re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", raw_code)
        and key not in raw_code
        and not raw_code.startswith(("gsk_", "sk-"))
        else None
    )
    raw_msg = err.get("message")
    msg = _sanitize(raw_msg, key).casefold() if isinstance(raw_msg, str) else ""
    return code, msg


def _request_diagnostic(message: str) -> str:
    # Provider messages can echo prompts or failed generations. Keep only
    # diagnostic vocabulary, never arbitrary quoted values or response fields.
    vocabulary = (
        "a an the and of for to in with when using must be is are not valid invalid "
        "unsupported supported required missing expected at least one contain word "
        "some form use this model does support cannot used together request too large "
        "maximum context length exceeded limit tokens less than greater equal positive "
        "messages message role content system user assistant empty string array number "
        "parameter value property schema response_format json_object json_schema json "
        "max_tokens max_completion_tokens temperature top_p reasoning_effort "
        "failed generate validate please adjust your prompt see failed_generation "
        "more details"
    )
    allowed = set(vocabulary.split())
    prefix = re.split(
        r"[<{]|\b(?:reasoning|chain.of.thought|authorization|bearer|api[_ -]?key)\b|"
        r"failed[_ ]generation\s*[:=]",
        message,
        maxsplit=1,
    )[0]
    words = re.findall(r"\w+", prefix)
    return " ".join(w if w in allowed else "[redacted]" for w in words) or "unavailable"


def _classify_http_error(
    response: httpx.Response, attempt: int, key: str
) -> ProviderError:
    status = response.status_code
    headers = _extract_rate_limit_headers(response.headers, key)
    retry_after = _parse_retry_after(response.headers.get("retry-after"))
    code, err_msg = _extract_provider_error_info(response, key)

    code_part = f", code={code}" if code else ""
    summary = f"HTTP {status}{code_part}"

    if status == 429:
        return RateLimitError(
            f"Rate limited ({summary})",
            status_code=status,
            provider_error_code=code,
            retry_after_seconds=retry_after,
            rate_limit_headers=headers,
            attempts=attempt,
            retryable=True,
        )
    if status == 408:
        return ProviderTimeout(
            f"Provider request timeout ({summary})",
            status_code=status,
            provider_error_code=code,
            retry_after_seconds=retry_after,
            rate_limit_headers=headers,
            attempts=attempt,
            retryable=True,
        )
    if status in (500, 502, 503, 504):
        return ProviderServerError(
            f"Provider server error ({summary})",
            status_code=status,
            provider_error_code=code,
            retry_after_seconds=retry_after,
            rate_limit_headers=headers,
            attempts=attempt,
            retryable=True,
        )
    if status in (401, 403):
        return AuthenticationError(
            f"Authentication failed ({summary})",
            status_code=status,
            provider_error_code=code,
            rate_limit_headers=headers,
            attempts=attempt,
            retryable=False,
        )
    is_model_evidence = (
        (code is not None and code.casefold() in MODEL_UNAVAILABLE_CODES)
        or status == 404
        or (
            "model" in err_msg
            and any(
                phrase in err_msg
                for phrase in (
                    "not found",
                    "does not exist",
                    "decommissioned",
                    "deprecated",
                    "unavailable",
                )
            )
        )
    )
    if is_model_evidence:
        return ModelUnavailableError(
            f"Model unavailable ({summary})",
            status_code=status,
            provider_error_code=code,
            rate_limit_headers=headers,
            attempts=attempt,
            retryable=False,
        )
    if 400 <= status < 500:
        rejection = InvalidRequestError(
            f"Invalid request ({summary})",
            status_code=status,
            provider_error_code=code,
            rate_limit_headers=headers,
            attempts=attempt,
            retryable=False,
        )
        rejection.local_diagnostic = _request_diagnostic(err_msg)
        return rejection
    return UnknownProviderError(
        f"Unknown provider failure ({summary})",
        status_code=status,
        provider_error_code=code,
        rate_limit_headers=headers,
        attempts=attempt,
        retryable=False,
    )


class GroqProvider:
    name = "groq"

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        jitter_fn: Callable[[float], float] | None = None,
    ):
        self.settings = settings
        self.model = settings.model
        self.transport = transport
        self._jitter_fn = jitter_fn if jitter_fn is not None else _default_jitter

    async def complete(
        self,
        system: str,
        user: str,
        schema: dict[str, object],
        *,
        options: GenerationOptions | None = None,
    ) -> Completion:
        cfg = self.settings
        eff_model = (
            options.model
            if options is not None and options.model is not None
            else self.model
        )
        eff_temp = (
            options.temperature
            if options is not None and options.temperature is not None
            else cfg.temperature
        )
        eff_top_p = (
            options.top_p
            if options is not None and options.top_p is not None
            else cfg.top_p
        )
        eff_max_out = (
            options.max_output_tokens
            if options is not None and options.max_output_tokens is not None
            else cfg.max_output_tokens
        )
        eff_format = (
            options.response_format
            if options is not None and options.response_format is not None
            else cfg.response_format
        )
        eff_timeout = (
            options.timeout_seconds
            if options is not None and options.timeout_seconds is not None
            else cfg.timeout
        )
        eff_retries = (
            options.retries
            if options is not None and options.retries is not None
            else cfg.retries
        )

        if options is not None:
            profile = resolve_model_profile(self.name, eff_model)
            option_errors = validate_options_against_profile(options, profile)
            if option_errors:
                raise InvalidRequestError(
                    "; ".join(option_errors),
                    status_code=400,
                    provider_error_code="unsupported_generation_option",
                    attempts=0,
                    retryable=False,
                )

        key = cfg.api_key.get_secret_value()
        if (
            not key
            or not key.isascii()
            or not key.isprintable()
            or " " in key
            or key in eff_model
            or key in user
        ):
            raise Unavailable(
                "Invalid provider credential configuration", category="configuration"
            )
        body: dict[str, object] = {
            "model": eff_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if eff_temp is not None:
            body["temperature"] = eff_temp
        if eff_top_p is not None:
            body["top_p"] = eff_top_p
        if eff_max_out is not None:
            body["max_completion_tokens"] = eff_max_out
        if eff_format == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "extraction", "strict": True, "schema": schema},
            }
        elif eff_format == "json_object":
            body["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(
            timeout=eff_timeout, transport=self.transport
        ) as client:
            for attempt in range(1, eff_retries + 2):
                try:
                    async with asyncio.timeout(eff_timeout):
                        response = await client.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {key}"},
                            json=body,
                        )
                except (TimeoutError, httpx.TimeoutException):
                    failure: ProviderError = ProviderTimeout(
                        "Request timed out", attempts=attempt, retryable=True
                    )
                except httpx.RequestError as exc:
                    failure = TransportError(
                        f"Network transport error ({type(exc).__name__})",
                        attempts=attempt,
                        retryable=True,
                    )
                else:
                    if response.is_success:
                        return self._parse(response, attempt, key)
                    failure = _classify_http_error(response, attempt, key)
                    if not failure.retryable:
                        raise failure

                if attempt > eff_retries:
                    raise failure

                retry_after = failure.retry_after_seconds
                if (
                    retry_after is not None
                    and retry_after > cfg.max_retry_delay_seconds
                ):
                    raise failure

                base = min(
                    cfg.max_retry_delay_seconds,
                    cfg.base_retry_delay_seconds * (2 ** (attempt - 1)),
                )
                jitter = max(0.0, self._jitter_fn(base * 0.25))
                delay = min(cfg.max_retry_delay_seconds, base + jitter)
                if retry_after is not None:
                    delay = min(cfg.max_retry_delay_seconds, max(delay, retry_after))
                await asyncio.sleep(delay)
        raise Unavailable()

    @staticmethod
    def _parse(response: httpx.Response, attempt: int, key: str) -> Completion:
        try:
            envelope = Envelope.model_validate_json(response.content)
            content = envelope.choices[0].message.content
            if key in content:
                raise InvalidOutput("Credential detected in output", attempts=attempt)
            data = envelope.usage
            usage = (
                Usage.model_validate(
                    {k: data[k] for k in Usage.model_fields if k in data}
                )
                if data
                else None
            )
            headers = _extract_rate_limit_headers(response.headers, key)
            finish_reason = envelope.choices[0].finish_reason
            if finish_reason is not None and key in finish_reason:
                finish_reason = None
            return Completion(content, usage, attempt, headers, finish_reason)
        except (ValidationError, IndexError):
            raise InvalidOutput(
                "Invalid provider response envelope", attempts=attempt
            ) from None
