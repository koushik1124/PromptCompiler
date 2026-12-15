import json

import httpx
import pytest
from pydantic import SecretStr

from promptcompiler.config import Settings
from promptcompiler.providers.base import (
    InvalidOutput,
    ProviderError,
    ProviderTimeout,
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
