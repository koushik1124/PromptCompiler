from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import Field, NonNegativeInt

from ..pir import Contract


class GenerationOptions(Contract):
    """Explicit per-call provider generation options."""

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_output_tokens: int | None = Field(default=None, ge=1, le=32768)
    response_format: Literal["json_schema", "json_object", "text"] | None = None
    model: str | None = Field(default=None, pattern=r"^\S+$")
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=120.0)
    retries: int | None = Field(default=None, ge=0, le=3)


class ProviderError(Exception):
    """Base provider error carrying sanitized diagnostic metadata."""

    default_category = "unknown"

    def __init__(
        self,
        message: str = "",
        *,
        category: str | None = None,
        status_code: int | None = None,
        provider_error_code: str | None = None,
        retry_after_seconds: float | None = None,
        rate_limit_headers: dict[str, str] | None = None,
        attempts: int = 1,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.category = category if category is not None else self.default_category
        self.status_code = status_code
        self.provider_error_code = provider_error_code
        self.retry_after_seconds = retry_after_seconds
        self.rate_limit_headers: dict[str, str] = (
            dict(rate_limit_headers) if rate_limit_headers is not None else {}
        )
        self.attempts = attempts
        self.retryable = retryable


class Unavailable(ProviderError):
    """Retryable transient provider unavailability."""

    default_category = "unavailable"


class RateLimitError(Unavailable):
    """HTTP 429 rate-limit response from provider."""

    default_category = "rate_limit"


class ProviderServerError(Unavailable):
    """HTTP 5xx server failure from provider."""

    default_category = "server_error"


class TransportError(Unavailable):
    """Network or transport-layer failure reaching provider."""

    default_category = "transport"


class ProviderTimeout(ProviderError):
    """Request timeout (local timeout or HTTP 408)."""

    default_category = "timeout"


class AuthenticationError(ProviderError):
    """HTTP 401/403 authentication or authorization failure."""

    default_category = "authentication"


class InvalidRequestError(ProviderError):
    """Permanent HTTP 4xx client/request rejection."""

    default_category = "invalid_request"
    local_diagnostic: str | None = None


class ModelUnavailableError(ProviderError):
    """Provider reported that the requested model is unavailable or not found."""

    default_category = "model_unavailable"


class UnknownProviderError(ProviderError):
    """Unclassified provider failure."""

    default_category = "unknown"


class InvalidOutput(ProviderError):
    """Provider returned an invalid envelope or invalid extraction JSON."""

    default_category = "invalid_output"


class Usage(Contract):
    prompt_tokens: NonNegativeInt | None = None
    completion_tokens: NonNegativeInt | None = None
    total_tokens: NonNegativeInt | None = None


@dataclass(frozen=True)
class Completion:
    content: str
    usage: Usage | None = None
    attempts: int = 1
    rate_limit_headers: dict[str, str] = field(default_factory=dict)
    finish_reason: str | None = None


def is_length_truncation(finish_reason: str | None) -> bool:
    """Return True when provider metadata indicates token-length truncation."""
    if finish_reason is None:
        return False
    return finish_reason.strip().casefold() in {"length", "max_tokens"}


class Provider(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def model(self) -> str: ...
    async def complete(
        self, system: str, user: str, schema: dict[str, object]
    ) -> Completion: ...


class FakeProvider:
    name = "fake"
    model = "fixture"

    def __init__(self, result: Completion | ProviderError):
        self.result = result
        self.calls: list[tuple[str, str, dict[str, object]]] = []
        self.call_options: list[GenerationOptions | None] = []

    async def complete(
        self,
        system: str,
        user: str,
        schema: dict[str, object],
        *,
        options: GenerationOptions | None = None,
    ) -> Completion:
        self.calls.append((system, user, schema))
        self.call_options.append(options)
        if isinstance(self.result, ProviderError):
            raise self.result
        return self.result
