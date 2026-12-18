"""Warehouse regression through the dashboard run endpoint and Groq transport."""

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from promptcompiler.api import create_app
from promptcompiler.config import Settings
from promptcompiler.engineer import RunRequest, RunResponse, execute_engineered_run
from promptcompiler.providers.base import Completion, FakeProvider, GenerationOptions
from promptcompiler.providers.groq import GroqProvider
from promptcompiler.routing.registry import TechniqueId

MODEL = "qwen/qwen3.8-27b"
TASK = (
    "A warehouse contains 800 items. 15% are damaged, "
    "25% of the remaining items are reserved, and the rest "
    "are sold at \u20b9350 each. Calculate the total sales revenue."
)
REQUEST = RunRequest(
    prompt=TASK,
    engineered_prompt=TASK,
    selected_techniques=(TechniqueId.LEAST_TO_MOST,),
)
STAGES = (
    "ltm_decompose",
    "ltm_solve_sp1",
    "ltm_solve_sp2",
    "ltm_solve_sp3",
    "ltm_solve_sp4",
    "ltm_synthesize",
)
QUESTIONS = (
    "Damaged items?",
    "Undamaged items?",
    "Sold after reservations?",
    "Sales revenue?",
)
ANSWERS = ("120 damaged", "680 undamaged", "510 sold", "178500 INR")
OUTPUTS = [
    json.dumps(
        {
            "subproblems": [
                {
                    "id": f"sp{i}",
                    "question": q,
                    "depends_on": [f"sp{i - 1}"] if i > 1 else [],
                }
                for i, q in enumerate(QUESTIONS, 1)
            ]
        }
    ),
    *(
        json.dumps({"subproblem_id": f"sp{i}", "answer": a, "summary": a})
        for i, a in enumerate(ANSWERS, 1)
    ),
    "\u20b9178,500",
]


class WarehouseProvider(FakeProvider):
    async def complete(
        self,
        system: str,
        user: str,
        schema: dict[str, object],
        *,
        options: GenerationOptions | None = None,
    ) -> Completion:
        self.result = Completion(OUTPUTS[len(self.calls)])
        return await super().complete(system, user, schema, options=options)


async def test_warehouse_fake() -> None:
    provider = WarehouseProvider(Completion(""))
    result = await execute_engineered_run(REQUEST, provider)
    assert result.execution_status == "completed"
    assert result.response == OUTPUTS[-1]
    assert result.executed_stages == STAGES
    assert result.provider_calls == 6
    assert result.engineering_usage.total_calls == 0
    assert [o.response_format for o in provider.call_options if o] == [
        "json_object"
    ] * 5 + ["text"]
    assert all(call[2] for call in provider.calls[:5])
    assert all(answer in provider.calls[-1][1] for answer in ANSWERS)


@pytest.mark.parametrize(
    ("failure", "json_answer"), [(3, False), (6, False), (None, False), (None, True)]
)
async def test_warehouse_http(
    failure: int | None, json_answer: bool, caplog: pytest.LogCaptureFixture
) -> None:
    prompt = TASK + (" Return a JSON object with key revenue." if json_answer else "")
    run = REQUEST.model_copy(update={"prompt": prompt, "engineered_prompt": prompt})
    final = json.dumps({"revenue": 178500}) if json_answer else OUTPUTS[-1]
    payloads: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        n = len(payloads)
        if n == failure:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "message": (
                            "Unsupported parameter temperature mock-private-key "
                            "sensitive_echo <think>the user request is valid</think>"
                        ),
                        "reasoning": "private_reasoning",
                        "failed_generation": "private_generation",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": final if n == 6 else OUTPUTS[n - 1]},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": [500, 500, 500, 500, 773, 25][n - 1]},
            },
        )

    settings = Settings(api_key=SecretStr("mock-private-key"), model=MODEL)
    assert settings.response_format == "json_object"
    provider = GroqProvider(settings, transport=httpx.MockTransport(respond))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(provider)), base_url="http://test"
    ) as client:
        response = await client.post("/api/v1/run", json=run.model_dump(mode="json"))
    result = RunResponse.model_validate_json(response.content)
    assert result.provider_calls == len(payloads) == (failure or 6)
    assert result.executed_stages == STAGES[: len(payloads)]
    assert result.engineering_usage.total_calls == 0
    for i, body in enumerate(payloads):
        messages = body["messages"]
        assert [m["role"] for m in messages] == ["system", "user"]
        assert all(m["content"].strip() for m in messages)
        assert body["model"] == MODEL
        assert body["max_completion_tokens"] == 1024
        assert body["temperature"] == 0
        assert "top_p" not in body
        if i < 5 or json_answer:
            assert body["response_format"] == {"type": "json_object"}
        else:
            assert "response_format" not in body
        assert (
            "Return one JSON object matching this schema" in messages[0]["content"]
        ) == (i < 5)
        if i >= 2:
            assert ANSWERS[i - 2] in messages[1]["content"]
        if i == 5:
            assert all(answer in messages[1]["content"] for answer in ANSWERS)
    if not failure:
        assert result.execution_status == "completed"
        assert result.response == final
        return
    assert result.execution_status == "provider_failed"
    assert result.response is None
    assert result.reported_usage.calls_missing_usage == 1
    if failure == 6:
        assert result.reported_usage.total_tokens == 2773
    assert "unsupported parameter temperature" not in response.text.lower()
    for secret in (
        "mock-private-key",
        "sensitive_echo",
        "private_reasoning",
        "private_generation",
        "the user request is valid",
    ):
        assert secret not in caplog.text + response.text
    assert f"'failed_stage': '{STAGES[failure - 1]}'" in caplog.text
    assert f"'completed_stages': {STAGES[: failure - 1]}" in caplog.text
    assert f"'remaining_attempts': {8 - failure}" in caplog.text
    for value in (
        "invalid_request_error",
        "unsupported parameter temperature",
        "400",
        "json_object" if failure < 6 else "text",
        "1024",
    ):
        assert value in caplog.text
