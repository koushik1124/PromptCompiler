import asyncio
import logging

import httpx
import pytest

from promptcompiler.api import create_app
from promptcompiler.providers.base import (
    Completion,
    FakeProvider,
    GenerationOptions,
    InvalidRequestError,
    Usage,
)

RUN = "/api/v1/run"
ENG = "/api/v1/engineer"
BODY = {
    "prompt": "Translate hello into French.",
    "engineered_prompt": "Translate hello into French.",
    "selected_techniques": ["direct_prompting"],
}


@pytest.fixture(autouse=True)
def production(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in {
        "APP_ENV": "production",
        "GROQ_API_KEY": "",
        "GROQ_RETRIES": "0",
        "GROQ_MODEL": "qwen/qwen3.8-27b",
        "CORS_ALLOWED_ORIGINS": "https://example.com",
    }.items():
        monkeypatch.setenv(k, v)


def client(provider: FakeProvider | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(provider)), base_url="https://test"
    )


async def test_routes_validation_and_no_key() -> None:
    async with client() as c:
        assert (await c.get("/health")).json() == {"status": "ok"}
        assert len((await c.get("/api/v1/techniques")).json()["techniques"]) == 9
        for path in ["/docs", "/openapi.json", "/redoc"]:
            assert (await c.get(path)).status_code == 404
        for path in ["execute", "execute/stream", "route", "analyze", "compile"]:
            assert (await c.post("/api/v1/" + path, json={})).status_code == 404
        for payload in [
            {"prompt": "  "},
            {"prompt": "a", "capture": True},
            {"prompt": "x", "model": "evil"},
            {"prompt": "x" * 5001},
            {"prompt": "x", "context": ["c" * 10001]},
            {"prompt": "x", "data": "a" * 66000},
        ]:
            assert (await c.post(ENG, json=payload)).status_code in (400, 413, 422)
        for smart in (False, True):
            r = await c.post(
                ENG,
                json={"prompt": BODY["prompt"], "use_llm_analysis": smart},
                headers={"Origin": "https://example.com"},
            )
            assert r.headers["access-control-allow-origin"] == "https://example.com"
            assert r.json()["analysis_source"] == (
                "deterministic_fallback" if smart else "deterministic"
            )
        assert (await c.post(RUN, json=BODY)).status_code == 503


async def test_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INSTANT_RPM", "1")
    p = FakeProvider(Completion("Bonjour"))
    async with client(p) as c:
        changes: list[dict[str, object]] = [
            {"max_provider_attempts": 9},
            {"max_output_tokens": 63},
            {"max_output_tokens": 1025},
            {"engineered_prompt": " "},
            {"execution_graph": []},
            {"selected_techniques": ["self_refine", "self_consistency"]},
        ]
        for change in changes:
            assert (await c.post(RUN, json={**BODY, **change})).status_code == 422
        assert not p.calls
        original = (await c.post(ENG, json={"prompt": BODY["prompt"]})).json()
        spoof = await c.post(
            ENG, json={"prompt": "Other"}, headers={"X-Forwarded-For": "9.9.9.9"}
        )
        assert spoof.status_code == 429 and "retry-after" in spoof.headers
        intent = original["detected_intent"]
        intent["original_prompt"] = "untrusted"
        res = await c.post(
            RUN, json={**BODY, "detected_intent": intent, "include_baseline": True}
        )
        assert res.json()["detected_intent"]["original_prompt"] == BODY["prompt"]
        assert res.json()["baseline_comparison"]["response"] == "Bonjour"
        assert len(p.calls) == 2
        assert (
            await c.post(RUN, json={**BODY, "include_baseline": True})
        ).status_code == 429


async def test_concurrency_cancellation_and_shared_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()

    class Slow(FakeProvider):
        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object],
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            started.set()
            await asyncio.Event().wait()
            return Completion("")

    monkeypatch.setenv("PROVIDER_ATTEMPTS_PER_HOUR", "8")
    p = Slow(Completion(""))
    async with client(p) as c:
        task = asyncio.create_task(c.post(RUN, json=BODY))
        await asyncio.wait_for(started.wait(), 3)
        try:
            assert (
                await c.post(ENG, json={"prompt": "Help", "use_llm_analysis": True})
            ).status_code == 429
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert (await c.post(RUN, json=BODY)).status_code == 429
        assert (await c.post(ENG, json={"prompt": "Help"})).status_code == 200


async def test_sanitized_partial(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    class Partial(FakeProvider):
        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object],
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            if self.calls:
                raise InvalidRequestError("secret-detail", status_code=400)
            return await super().complete(system, user, schema)

    monkeypatch.setenv("PROVIDER_ATTEMPTS_PER_HOUR", "9")
    async with client(Partial(Completion("answer", Usage(total_tokens=11)))) as c:
        r = await c.post(RUN, json={**BODY, "include_baseline": True})
        assert r.json()["response"] == "answer"
        assert r.json()["baseline_comparison"]["error"]
        assert "secret-detail" not in r.text + caplog.text
        assert "Translate hello" not in caplog.text
        assert '"attempts": 2' in caplog.text and '"reported_tokens": 11' in caplog.text
        assert (await c.post(RUN, json=BODY)).status_code == 429


def test_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "*")
    with pytest.raises(ValueError):
        create_app()


async def test_validation_status_and_array_format() -> None:
    import json

    from pydantic import SecretStr

    from promptcompiler.config import Settings
    from promptcompiler.providers.groq import GroqProvider

    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "malformed"}}]}
        )

    groq = GroqProvider(
        Settings(api_key=SecretStr("fixture-key"), model="qwen/qwen3.8-27b", retries=0),
        transport=httpx.MockTransport(respond),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(groq)), base_url="https://test"
    ) as c:
        for kind in ("array", "object"):
            prompt = f"Return a JSON {kind} containing the numbers 1 and 2."
            r = await c.post(
                RUN, json={**BODY, "prompt": prompt, "engineered_prompt": prompt}
            )
            assert r.json()["execution_status"] == "validation_failed"
            assert r.json()["response"] == "malformed"
    assert "response_format" not in requests[0]
    assert requests[1]["response_format"] == {"type": "json_object"}


async def test_engineered_timer_excludes_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from promptcompiler import engineer

    timestamps = iter([0.0, 2.0, 2.0, 7.0])
    monkeypatch.setattr(
        engineer, "time", SimpleNamespace(monotonic=lambda: next(timestamps))
    )
    async with client(FakeProvider(Completion("Bonjour"))) as c:
        result = (await c.post(RUN, json={**BODY, "include_baseline": True})).json()
        assert result["latency_seconds"] == 2.0
        assert result["baseline_comparison"]["latency_seconds"] == 5.0


async def test_peer_reservations_and_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from fastapi import HTTPException

    from promptcompiler import public

    now = 10.0
    monkeypatch.setattr(public, "time", SimpleNamespace(monotonic=lambda: now))
    limits = public.Limits({"PROVIDER_ATTEMPTS_PER_HOUR": "2"})
    limits.admit("first", "SMART", 2)
    with pytest.raises(HTTPException) as e:
        limits.admit("second", "SMART", 2)
    assert e.value.status_code == 429
    m = public.Meter(FakeProvider(Completion("test")), limits, 2, {})
    await m.complete("a", "b", {})
    await m.complete("a", "b", {})
    assert m.missing == 2 and len(limits.used) == 2
    with pytest.raises(HTTPException):
        limits.admit("second", "SMART", 2)
    now += 3601
    limits.admit("second", "SMART", 2)


async def test_public_timeout_releases_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXECUTION_TIMEOUT_SECONDS", "1")

    class FirstSlow(FakeProvider):
        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object],
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            if not self.calls:
                self.calls.append((system, user, schema))
                await asyncio.sleep(10)
            return Completion("Bonjour")

    async with client(FirstSlow(Completion(""))) as c:
        assert (await c.post(RUN, json=BODY)).status_code == 504
        assert (await c.post(RUN, json=BODY)).json()["response"] == "Bonjour"


async def test_preflight_restricted_to_configured_origin() -> None:
    async with client() as c:
        for origin, expected in [
            ("https://example.com", 200),
            ("https://other.example.com", 400),
        ]:
            r = await c.options(
                ENG,
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            assert r.status_code == expected
            assert (r.headers.get("access-control-allow-origin") == origin) == (
                expected == 200
            )
