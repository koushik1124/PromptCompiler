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


def _prod_groq(
    monkeypatch: pytest.MonkeyPatch,
    handler: object,
    *,
    retries: int = 0,
) -> object:
    from pydantic import SecretStr

    from promptcompiler.config import Settings
    from promptcompiler.providers.groq import GroqProvider

    monkeypatch.setenv("GROQ_RESPONSE_FORMAT", "json_object")
    monkeypatch.setenv("GROQ_RETRIES", str(retries))
    monkeypatch.setenv("INSTANT_RPM", "30")
    monkeypatch.setenv("COMPARE_RPM", "1")
    monkeypatch.setenv("PROVIDER_ATTEMPTS_PER_HOUR", "60")
    return GroqProvider(
        Settings(
            api_key=SecretStr("gsk_fixture_secret_key"),
            model="qwen/qwen3.8-27b",
            retries=retries,
            response_format="json_object",
        ),
        transport=httpx.MockTransport(handler),  # type: ignore[arg-type]
    )


async def test_compare_rest_vs_websockets_payload_parity_under_meter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    requests: list[dict[str, object]] = []
    prompt = (
        "Explain the difference between REST APIs and WebSockets in a table with "
        "five comparison points. Keep the response under 150 words."
    )

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "| A | B |\n|---|---|\n| 1 | 2 |"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 30,
                    "completion_tokens": 40,
                    "total_tokens": 70,
                },
            },
        )

    groq = _prod_groq(monkeypatch, respond)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(groq)),  # type: ignore[arg-type]
        base_url="https://test",
    ) as c:
        eng = (
            await c.post(ENG, json={"prompt": prompt, "use_llm_analysis": False})
        ).json()
        res = (
            await c.post(
                RUN,
                json={
                    "prompt": prompt,
                    "engineered_prompt": eng["engineered_prompt"],
                    "selected_techniques": eng["selected_techniques"],
                    "detected_intent": eng["detected_intent"],
                    "include_baseline": True,
                    "use_llm_analysis": False,
                },
            )
        ).json()

    assert res["execution_status"] == "completed"
    assert res["baseline_comparison"]["execution_status"] == "completed"
    assert len(requests) == 2
    for req_body in requests:
        assert req_body["model"] == "qwen/qwen3.8-27b"
        assert req_body["temperature"] == 0.0
        assert req_body["max_completion_tokens"] == 1024
        assert "response_format" not in req_body


@pytest.mark.parametrize(
    ("status_code", "payload", "headers", "expected_status", "expected_msg_part"),
    [
        (
            429,
            {"error": {"code": "rate_limit_exceeded", "message": "Rate limit reached"}},
            {"Retry-After": "12", "x-ratelimit-remaining-tokens": "0"},
            "rate_limited",
            "rate limit",
        ),
        (
            408,
            {"error": {"code": "timeout", "message": "Timed out"}},
            {},
            "provider_timeout",
            "timed out",
        ),
        (
            401,
            {"error": {"code": "invalid_api_key", "message": "Invalid API Key"}},
            {},
            "authentication_failed",
            "credentials unavailable",
        ),
        (
            404,
            {"error": {"code": "model_not_found", "message": "Model not found"}},
            {},
            "model_unavailable",
            "model is unavailable",
        ),
    ],
)
async def test_compare_baseline_error_classification_and_sanitized_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    status_code: int,
    payload: dict[str, object],
    headers: dict[str, str],
    expected_status: str,
    expected_msg_part: str,
) -> None:
    caplog.set_level(logging.INFO)
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": "Engineered OK"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 163,
                        "total_tokens": 263,
                    },
                },
            )
        return httpx.Response(status_code, json=payload, headers=headers)

    groq = _prod_groq(monkeypatch, respond)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(groq)),  # type: ignore[arg-type]
        base_url="https://test",
    ) as c:
        res = (await c.post(RUN, json={**BODY, "include_baseline": True})).json()

    assert res["execution_status"] == "completed"
    assert res["response"] == "Engineered OK"
    assert res["reported_usage"]["total_tokens"] == 263
    base = res["baseline_comparison"]
    assert base["execution_status"] == expected_status
    assert base["response"] is None
    assert base["provider_calls"] == 1
    assert base["reported_usage"]["total_tokens"] is None
    assert expected_msg_part in base["error"].lower()
    assert "gsk_fixture_secret_key" not in caplog.text + str(res)
    assert "Translate hello" not in caplog.text
    assert '"baseline_stage": "baseline_direct"' in caplog.text
    assert f'"http_status": {status_code}' in caplog.text


async def test_meter_preserves_invalid_request_diagnostics_and_both_failures(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "message": (
                            "Unsupported parameter top_p gsk_fixture_secret_key "
                            "<think>private</think>"
                        ),
                    }
                },
            )
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": "rate_limit_exceeded",
                    "message": "secret prompt echo",
                }
            },
            headers={"Retry-After": "9", "x-ratelimit-remaining-requests": "0"},
        )

    groq = _prod_groq(monkeypatch, respond)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(groq)),  # type: ignore[arg-type]
        base_url="https://test",
    ) as c:
        res = (await c.post(RUN, json={**BODY, "include_baseline": True})).json()

    assert res["execution_status"] == "provider_failed"
    assert res["baseline_comparison"]["execution_status"] == "rate_limited"
    assert "unsupported parameter" not in str(res).lower()
    assert "gsk_fixture_secret_key" not in caplog.text + str(res)
    assert "secret prompt echo" not in caplog.text + str(res)
    assert "unsupported parameter" in caplog.text.lower()
    assert "rate_limit_exceeded" in caplog.text
    assert "baseline_direct" in caplog.text
    assert "direct_execute" in caplog.text


async def test_compare_engineered_failure_preserves_successful_baseline_and_truncation(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": {"code": "server_error"}})
        if calls == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Baseline ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 8,
                        "total_tokens": 20,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "partial cut"}, "finish_reason": "length"}
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 1024,
                    "total_tokens": 1044,
                },
            },
        )

    groq = _prod_groq(monkeypatch, respond)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(groq)),  # type: ignore[arg-type]
        base_url="https://test",
    ) as c:
        res1 = (await c.post(RUN, json={**BODY, "include_baseline": True})).json()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(groq)),  # type: ignore[arg-type]
        base_url="https://test",
    ) as c:
        res2 = (await c.post(RUN, json={**BODY, "include_baseline": True})).json()

    assert res1["execution_status"] == "provider_failed"
    assert res1["reported_usage"]["total_tokens"] is None
    assert res1["baseline_comparison"]["execution_status"] == "completed"
    assert res1["baseline_comparison"]["response"] == "Baseline ok"
    assert res1["baseline_comparison"]["reported_usage"]["total_tokens"] == 20
    assert '"provider_error": "server_error"' in caplog.text

    assert res2["execution_status"] == "output_truncated"
    assert res2["response"] is None
    assert res2["reported_usage"]["total_tokens"] == 1044
    assert "truncated" in res2["error"].lower()
    assert res2["baseline_comparison"]["execution_status"] == "output_truncated"
    assert res2["baseline_comparison"]["response"] is None
    assert res2["baseline_comparison"]["reported_usage"]["total_tokens"] == 1044
    assert '"finish_reason": "length"' in caplog.text


async def test_meter_forwards_options_and_context_unwraps_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from promptcompiler.engine.context import ContextExecutionError, ExecutionContext
    from promptcompiler.engine.contracts import ExecutionBudget, PromptMessage
    from promptcompiler.public import Limits, Meter

    fake = FakeProvider(Completion("Bonjour"))
    limits = Limits({"CORS_ALLOWED_ORIGINS": "https://example.com"})
    meter = Meter(fake, limits, 4, {})
    opts = GenerationOptions(
        response_format="text", max_output_tokens=256, temperature=0.2
    )
    await meter.complete("sys", "usr", {}, options=opts)
    assert fake.call_options == [opts]

    def fail_400(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "type": "invalid_request_error",
                    "message": "Invalid model parameter",
                }
            },
        )

    groq = _prod_groq(monkeypatch, fail_400)
    wrapped = Meter(groq, limits, 4, {})  # type: ignore[arg-type]
    ctx = ExecutionContext(
        provider=wrapped,
        budget=ExecutionBudget(max_provider_attempts=2, max_output_tokens_per_call=512),
    )
    with pytest.raises(ContextExecutionError):
        await ctx.call(
            "test_stage",
            (PromptMessage(role="user", content="hello"),),
            options=GenerationOptions(response_format="text"),
        )
    assert ctx.local_rejection is not None
    assert ctx.local_rejection["failed_stage"] == "test_stage"
    assert ctx.local_rejection["http_status"] == 400
    assert ctx.local_rejection["response_format"] == "text"
    assert ctx.local_rejection["max_completion_tokens"] == 512


async def test_smart_analysis_uses_json_while_execution_uses_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    requests: list[dict[str, object]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "primary_objective": "Explain REST vs WebSockets",
                                        "task_category": "software_engineering",
                                        "task_complexity": "simple",
                                        "expected_output": "Markdown table",
                                        "essential_constraints": ["under 150 words"],
                                        "missing_information": [],
                                        "clarification_questions": [],
                                        "optional_clarifications": [],
                                        "clarification_required": False,
                                        "characteristics": {
                                            "multi_step_reasoning": False,
                                            "sequential_dependencies": False,
                                            "structured_output": False,
                                            "creative_generation": False,
                                            "has_negative_constraints": False,
                                            "has_examples": False,
                                            "needs_verification": False,
                                            "needs_external_facts": False,
                                            "already_clear_and_effective": False,
                                        },
                                    }
                                )
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"total_tokens": 50},
                },
            )
        if len(requests) == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "Compare REST vs WebSockets in 5 rows under 150 words."
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"total_tokens": 40},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "| Feature | REST | WS |"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": 60},
            },
        )

    groq = _prod_groq(monkeypatch, respond)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(groq)),  # type: ignore[arg-type]
        base_url="https://test",
    ) as c:
        eng = (
            await c.post(
                ENG,
                json={
                    "prompt": "Explain REST vs WebSockets under 150 words.",
                    "use_llm_analysis": True,
                },
            )
        ).json()
        run_res = (
            await c.post(
                RUN,
                json={
                    "prompt": "Explain REST vs WebSockets under 150 words.",
                    "engineered_prompt": eng["engineered_prompt"],
                    "selected_techniques": eng["selected_techniques"],
                    "include_baseline": True,
                },
            )
        ).json()

    assert len(requests) == 4
    assert requests[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in requests[1]
    assert "response_format" not in requests[2]
    assert "response_format" not in requests[3]
    assert run_res["execution_status"] == "completed"
    assert run_res["baseline_comparison"]["execution_status"] == "completed"
