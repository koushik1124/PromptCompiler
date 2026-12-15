import asyncio
import json

import httpx
import pytest
from pydantic import SecretStr

from promptcompiler.config import Settings
from promptcompiler.providers.base import (
    AuthenticationError,
    InvalidOutput,
    InvalidRequestError,
    ModelUnavailableError,
    ProviderError,
    ProviderServerError,
    ProviderTimeout,
    RateLimitError,
    TransportError,
    Unavailable,
)
from promptcompiler.providers.groq import GroqProvider


def config(mode: str = "json_schema") -> Settings:
    return Settings.model_validate(
        {
            "api_key": SecretStr("test-private-key"),
            "model": "example",
            "response_format": mode,
        }
    )


@pytest.mark.parametrize("mode", ["json_object", "json_schema", "text"])
async def test_modes(mode: str) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-private-key"
        body = json.loads(request.content)
        assert body["model"] == "example"
        if mode == "text":
            assert "response_format" not in body
        else:
            assert body["response_format"]["type"] == mode
        if mode == "json_schema":
            assert body["response_format"]["json_schema"]["strict"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"total_tokens": 4, "extra": 1},
            },
        )

    result = await GroqProvider(config(mode), httpx.MockTransport(handle)).complete(
        "s", "u", {}
    )
    assert result.usage and result.usage.total_tokens == 4


@pytest.mark.parametrize(
    ("status", "error", "count"),
    [
        (429, Unavailable, 2),
        (503, Unavailable, 2),
        (401, ProviderError, 1),
        (0, ProviderTimeout, 2),
        (200, InvalidOutput, 1),
    ],
)
async def test_errors(
    status: int,
    error: type[ProviderError],
    count: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if status == 0:
            raise httpx.ReadTimeout("test-private-key")
        return httpx.Response(status, text="test-private-key")

    provider = GroqProvider(config(), httpx.MockTransport(handle))
    with pytest.raises(error) as caught:
        await provider.complete("s", "u", {})
    assert calls == count
    assert "test-private-key" not in str(caught.value) + caplog.text + repr(
        provider.settings
    )


async def test_recovery() -> None:
    replies = iter(
        [
            httpx.Response(500),
            httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]}),
        ]
    )
    provider = GroqProvider(config(), httpx.MockTransport(lambda _: next(replies)))
    result = await provider.complete("s", "u", {})
    assert result.attempts == 2 and result.usage is None


async def test_typed_classifications_and_headers() -> None:
    def make_transport(
        status: int,
        payload: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, json=payload, headers=headers)

        return httpx.MockTransport(handler)

    cfg0 = config().model_copy(update={"retries": 0})

    # HTTP 429 -> RateLimitError (subclass of Unavailable) with Retry-After + rate-limit headers
    with pytest.raises(RateLimitError) as r429:
        await GroqProvider(
            cfg0,
            make_transport(
                429,
                payload={
                    "error": {
                        "code": "rate_limit_exceeded",
                        "message": "test-private-key",
                    }
                },
                headers={
                    "Retry-After": "1.5",
                    "x-ratelimit-remaining-tokens": "0",
                    "x-ratelimit-reset-requests": "2s",
                },
            ),
        ).complete("s", "u", {})
    assert isinstance(r429.value, Unavailable)
    assert r429.value.status_code == 429
    assert r429.value.provider_error_code == "rate_limit_exceeded"
    assert r429.value.retry_after_seconds == 1.5
    assert r429.value.rate_limit_headers["x-ratelimit-remaining-tokens"] == "0"
    assert "test-private-key" not in str(r429.value)

    # HTTP 503 -> ProviderServerError (subclass of Unavailable)
    with pytest.raises(ProviderServerError) as r503:
        await GroqProvider(cfg0, make_transport(503)).complete("s", "u", {})
    assert isinstance(r503.value, Unavailable)
    assert r503.value.status_code == 503

    # HTTP 408 -> ProviderTimeout
    with pytest.raises(ProviderTimeout) as r408:
        await GroqProvider(cfg0, make_transport(408)).complete("s", "u", {})
    assert r408.value.status_code == 408

    # HTTP 401 -> AuthenticationError (not retried even when retries=2)
    calls = 0

    def auth_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": {"code": "invalid_api_key"}})

    with pytest.raises(AuthenticationError) as r401:
        await GroqProvider(
            config().model_copy(update={"retries": 2}),
            httpx.MockTransport(auth_handler),
        ).complete("s", "u", {})
    assert calls == 1 and r401.value.provider_error_code == "invalid_api_key"

    # HTTP 400 invalid_request -> InvalidRequestError (not retried)
    with pytest.raises(InvalidRequestError) as r400:
        await GroqProvider(
            cfg0,
            make_transport(400, payload={"error": {"type": "invalid_request_error"}}),
        ).complete("s", "u", {})
    assert r400.value.status_code == 400

    # HTTP 404 model_not_found -> ModelUnavailableError (not retried)
    with pytest.raises(ModelUnavailableError) as r404:
        await GroqProvider(
            cfg0,
            make_transport(
                404,
                payload={
                    "error": {"code": "model_not_found", "message": "No such model"}
                },
            ),
        ).complete("s", "u", {})
    assert r404.value.status_code == 404

    # Network error -> TransportError
    def net_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(TransportError):
        await GroqProvider(cfg0, httpx.MockTransport(net_err)).complete("s", "u", {})


async def test_retry_after_and_bounded_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded_sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # Retry-After=1.2 > base backoff (0.05) -> respects Retry-After=1.2
    replies = iter(
        [
            httpx.Response(429, headers={"Retry-After": "1.2"}),
            httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]}),
        ]
    )
    cfg = config().model_copy(
        update={
            "retries": 1,
            "base_retry_delay_seconds": 0.05,
            "max_retry_delay_seconds": 5.0,
        }
    )
    res = await GroqProvider(
        cfg,
        httpx.MockTransport(lambda _: next(replies)),
        jitter_fn=lambda upper: upper * 0.5,
    ).complete("s", "u", {})
    assert res.attempts == 2
    assert recorded_sleeps == [1.2]

    # Retry-After exceeding max_retry_delay_seconds -> fails fast without sleeping
    recorded_sleeps.clear()
    calls = 0

    def huge_retry(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "120"})

    with pytest.raises(RateLimitError) as caught:
        await GroqProvider(cfg, httpx.MockTransport(huge_retry)).complete("s", "u", {})
    assert calls == 1
    assert recorded_sleeps == []
    assert caught.value.retry_after_seconds == 120.0
