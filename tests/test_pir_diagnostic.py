import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from promptcompiler.analyzer import build_messages
from promptcompiler.api import create_app
from promptcompiler.compiler.service import PromptCompilerService
from promptcompiler.config import Settings
from promptcompiler.experiments.m5_runner import (
    BudgetedPacedProvider,
    GlobalBudgetConfig,
    GlobalExperimentState,
    M5ExperimentConfig,
    run_p1_compiled,
)
from promptcompiler.experiments.pir_diagnostic import capture, load_case
from promptcompiler.pir import Extraction, Request
from promptcompiler.providers.base import Completion, FakeProvider, Usage
from promptcompiler.providers.groq import GroqProvider


def fixture_content(kind: str) -> str:
    data: dict[str, object] = {field: [] for field in Extraction.model_fields}
    goal = {
        "text": "Extract vendor_name, invoice_number, and total_eur",
        "source": "explicit",
        "strength": "mandatory",
        "rationale": None,
    }
    data.update(
        primary_objective=goal,
        task_category="analysis",
        task_complexity="simple",
        explicit_constraints=[{**goal, "text": "zero markdown fences"}],
        output_requirements=[{**goal, "text": "raw JSON object"}],
    )
    if kind == "malformed":
        return '{"task_category":'
    if kind == "missing":
        del data["instructions"]
    if kind == "enum":
        data["task_category"] = "invalid-category"
    if kind == "conditional":
        data["primary_objective"] = None
    if kind == "evidence":
        data["available_context"] = ["invented excerpt"]
    if kind == "nested":
        data["instructions"] = [{**goal, "source": "fabricated", "strength": "maybe"}]
    if kind == "provenance":
        data["instructions"] = [{**goal, "source": "inferred"}]
    return json.dumps(data)


@pytest.mark.parametrize(
    ("kind", "stage", "error_type", "loc"),
    [
        ("malformed", "json_decoding", "json_invalid", []),
        ("missing", "extraction_validation", "missing", ["instructions"]),
        ("enum", "extraction_validation", "enum", ["task_category"]),
        ("conditional", "conditional_consistency", "value_error", []),
        ("evidence", "evidence_grounding", "value_error", []),
        (
            "nested",
            "extraction_validation",
            "literal_error",
            ["instructions", 0, "source"],
        ),
        ("provenance", "conditional_consistency", "value_error", ["instructions", 0]),
        ("valid", None, None, []),
    ],
)
async def test_capture(
    tmp_path: Path,
    kind: str,
    stage: str | None,
    error_type: str | None,
    loc: list[str | int],
) -> None:
    cfg, case = load_case()
    content = fixture_content(kind)
    fake = FakeProvider(
        Completion(
            content,
            Usage(prompt_tokens=12, completion_tokens=34),
            rate_limit_headers={"authorization": "never-persist"},
            finish_reason="stop",
        )
    )
    path = await capture(cfg, case, fake, tmp_path)
    assert fake.calls == [
        build_messages(Request(instruction=case.original_instruction))
    ]
    opts = fake.call_options[0]
    assert opts and opts.retries == 0 and opts.max_output_tokens == 2048
    assert (
        opts.model == cfg.model
        and opts.temperature == 0
        and opts.response_format == "json_object"
    )
    raw = path.read_text()
    assert "never-persist" not in raw
    record = json.loads(raw)
    assert record["raw_completion"] == content
    assert record["parsed_json"] == (
        None if kind == "malformed" else json.loads(content)
    )
    assert record["supplied_context"] == list(case.supplied_context)
    assert record["finish_reason"] == "stop"
    assert record["usage"]["completion_tokens"] == 34
    assert record["usage"]["prompt_tokens"] == 12
    assert record["first_failed_stage"] == stage
    if stage is None:
        assert (
            record["validated_pir"]["original_instruction"] == case.original_instruction
        )
        assert (
            record["error_count"] == 0
            and record["last_successful_stage"] == "pir_validation"
        )
        return
    assert record["validated_pir"] is None
    assert (
        record["error_count"] == len(record["errors"]) == (2 if kind == "nested" else 1)
    )
    issue = record["errors"][0]
    assert (issue["stage"], issue["type"], issue["loc"]) == (stage, error_type, loc)
    assert issue["msg"] and "input" not in issue and "ctx" not in issue
    if kind == "evidence":
        assert issue["rejected_fields"] == [["available_context", 0]]
        assert record["last_successful_stage"] == "extraction_validation"
    if kind == "conditional":
        assert issue["rejected_fields"] == [["primary_objective"], ["ambiguities"]]
    if kind == "nested":
        assert record["errors"][1]["loc"] == ["instructions", 0, "strength"]


@pytest.mark.parametrize(
    "content",
    [
        '{"reasoning":"private-data"}',
        "<think>private-data</think>",
        "Authorization: Bearer private-data",
        "gsk_private-data",
    ],
)
async def test_diagnostic_suppression(tmp_path: Path, content: str) -> None:
    cfg, case = load_case()
    path = await capture(cfg, case, FakeProvider(Completion(content)), tmp_path)
    assert "private-data" not in path.read_text()
    assert json.loads(path.read_bytes())["finish_reason"] is None


@pytest.mark.parametrize(
    ("kind", "reason"), [("valid", "stop"), ("malformed", "stop"), ("missing", None)]
)
async def test_groq_to_p1_record(kind: str, reason: str | None) -> None:
    cfg, case = load_case()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        first = len(calls) == 1
        content = (
            fixture_content(kind)
            if first
            else '{"vendor_name":"Northwind Freight","invoice_number":"INV-4092","total_eur":1280}'
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": content, "reasoning": "private"},
                        "finish_reason": reason if first else "downstream",
                    }
                ]
            },
        )

    provider = GroqProvider(
        Settings(api_key=SecretStr("fixture-key"), model=cfg.model, retries=0),
        httpx.MockTransport(handler),
    )
    config = M5ExperimentConfig(
        experiment_id="offline",
        global_budget=GlobalBudgetConfig(min_spacing_seconds=0.0),
    )
    paced = BudgetedPacedProvider(provider, GlobalExperimentState(config.global_budget))
    record = await run_p1_compiled(
        run_idx=1,
        case=case,
        paced_provider=paced,
        cfg=config,
        service=PromptCompilerService(),
    )
    assert record.pir_finish_reason == record.finish_reason == reason
    if kind == "valid":
        assert record.compiled_stages and record.selected_techniques
        assert record.final_output and len(calls) > 1
        assert record.execution_status == "COMPLETED"
    else:
        assert len(calls) == 1 and record.execution_status == "VALIDATION_FAILED"
        assert not record.compiled_stages and not record.selected_techniques


async def test_public_capture_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    fake = FakeProvider(Completion("secret-invalid-value"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(fake)), base_url="http://local"
    ) as client:
        for endpoint in ("/api/v1/analyze", "/api/v1/execute"):
            response = await client.post(
                endpoint,
                json={"instruction": "hello", "local_capture": "sensitive-value"},
            )
            assert response.status_code == 422
            assert "sensitive-value" not in response.text
        assert not fake.calls
        response = await client.post("/api/v1/analyze", json={"instruction": "hello"})
        assert (
            response.status_code == 502 and "secret-invalid-value" not in response.text
        )
    assert not (tmp_path / ".pir-diagnostics").exists()


async def test_truncation_keeps_provider_evidence(tmp_path: Path) -> None:
    cfg, case = load_case()
    fake = FakeProvider(Completion('{"partial":', finish_reason="length"))
    record = json.loads((await capture(cfg, case, fake, tmp_path)).read_bytes())
    assert record["first_failed_stage"] == "output_truncated"
    assert record["finish_reason"] == "length" and record["error_count"] == 0
    assert len(fake.calls) == 1


async def test_single_request_wire_contract(tmp_path: Path) -> None:
    cfg, case = load_case()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        body = json.loads(request.content)
        assert body["model"] == cfg.model and body["temperature"] == 0.0
        assert body["response_format"] == {"type": "json_object"}
        assert body["max_completion_tokens"] == 2048
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": fixture_content("valid"),
                            "reasoning": "hidden-data",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    provider = GroqProvider(
        Settings(api_key=SecretStr("fixture-key"), model=cfg.model, retries=0),
        httpx.MockTransport(handler),
    )
    path = await capture(cfg, case, provider, tmp_path)
    assert len(calls) == 1 and json.loads(path.read_bytes())["validated_pir"]
    assert (
        "hidden-data" not in path.read_text() and "fixture-key" not in path.read_text()
    )
