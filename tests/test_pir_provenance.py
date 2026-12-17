"""Replay real v1 output and two hand-edited alternatives. No model calls."""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from promptcompiler.analyzer import (
    ValidationIssue,
    build_messages,
    load_prompt,
    parse_extraction,
)
from promptcompiler.compiler.demonstrations import SimulationFakeProvider
from promptcompiler.compiler.service import ExecuteRequest, PromptCompilerService
from promptcompiler.experiments.pir_diagnostic import capture, load_case
from promptcompiler.pir import Extraction, Request
from promptcompiler.providers.base import Completion, FakeProvider

FIXTURE = Path(__file__).parent / "fixtures" / "pir_evidence_v1.json"
CAPTURED = json.loads(FIXTURE.read_bytes())
REQUEST = Request(instruction=CAPTURED["original_instruction"])
RAW: str = CAPTURED["raw_completion"]
QUOTES = ("numeric total_eur", "zero markdown fences")
PARAPHRASES = ("total_eur is a number", "No markdown fences in output")


def manual_fixture(source: str) -> str:
    data = json.loads(RAW)
    for i, quote in enumerate(QUOTES, 1):
        criterion = data["success_criteria"][i]
        if source == "explicit":
            criterion["text"] = quote
        else:
            criterion["source"] = "inferred"
            criterion["rationale"] = f"Operationalizes the mandatory wording '{quote}'."
    return json.dumps(data)


@pytest.mark.parametrize("version", ["analyzer-v1", "analyzer-v2"])
async def test_unmodified_capture_still_fails(tmp_path: Path, version: str) -> None:
    cfg, case = load_case()
    assert REQUEST.instruction == case.original_instruction
    fake = FakeProvider(Completion(RAW, finish_reason="stop"))
    path = await capture(cfg, case, fake, tmp_path, prompt_version=version)
    record = json.loads(path.read_bytes())
    assert record["raw_completion"] == RAW
    assert record["error_count"] == 1
    assert record["last_successful_stage"] == "extraction_validation"
    assert record["first_failed_stage"] == "evidence_grounding"
    error = record["errors"][0]
    assert error["msg"] == "Value error, Unsupported explicit claim"
    assert error["rejected_fields"] == [
        ["success_criteria", 1, "text"],
        ["success_criteria", 2, "text"],
    ]
    assert [
        item["text"] for item in record["parsed_json"]["success_criteria"][1:]
    ] == list(PARAPHRASES)
    [(system, user, schema)] = fake.calls
    baseline, expected_user, expected_schema = build_messages(REQUEST)
    assert user == expected_user and schema == expected_schema
    assert record["prompt_version"] == version
    template = system.split("\nJSON Schema\n")[0]
    assert record["prompt_sha256"] == hashlib.sha256(template.encode()).hexdigest()
    assert record["system_sha256"] == hashlib.sha256(system.encode()).hexdigest()
    assert fake.call_options[0] and fake.call_options[0].max_output_tokens == 2048
    if version == "analyzer-v2":
        assert system == baseline and "exactly five rows" in template
        assert all(
            term not in template
            for term in ("Northwind Freight", "INV-4092", "total_eur", "invoice")
        )
    else:
        assert system != baseline
        assert system == build_messages(REQUEST, load_prompt("analyzer-v1").template)[0]


@pytest.mark.parametrize("source", ["explicit", "inferred"])
def test_manual_alternatives_validate(source: str) -> None:
    content = manual_fixture(source)
    _, pir = parse_extraction(REQUEST, content)
    criteria = pir.success_criteria[1:]
    assert tuple(c.text for c in criteria) == (
        QUOTES if source == "explicit" else PARAPHRASES
    )
    assert all(c.source == source and c.strength == "mandatory" for c in criteria)
    assert all(bool(c.rationale) == (source == "inferred") for c in criteria)
    assert [c.model_dump() for c in pir.explicit_constraints] == json.loads(RAW)[
        "explicit_constraints"
    ]


async def test_simulated_csv_pipeline() -> None:
    instruction = "Return a CSV with exactly five rows."
    goal = {
        "text": instruction,
        "source": "explicit",
        "strength": "mandatory",
        "rationale": None,
    }
    data: dict[str, object] = {field: [] for field in Extraction.model_fields}
    data.update(
        primary_objective=goal,
        task_category="other",
        task_complexity="simple",
        explicit_constraints=[{**goal, "text": "exactly five rows"}],
        output_requirements=[{**goal, "text": "CSV"}],
        success_criteria=[
            {
                "text": "The output contains exactly five CSV rows",
                "source": "inferred",
                "strength": "mandatory",
                "rationale": "Operationalizes the explicit requirement 'exactly five rows'.",
            }
        ],
    )
    content = json.dumps(data)
    output = "1,a\n2,b\n3,c\n4,d\n5,e"
    provider = SimulationFakeProvider(responses=[content], default_text=output)
    result = await PromptCompilerService().execute(
        ExecuteRequest(instruction=instruction),
        provider,
    )
    assert result.pir and result.pir.success_criteria[0].source == "inferred"
    assert result.pir.success_criteria[0].strength == "mandatory"
    assert result.strategy_plan and result.strategy_plan.selected_techniques
    assert result.compiled_plan and result.compiled_plan.stages
    assert len(provider.calls) > 1 and result.final_output == output
    assert result.validation_report and result.validation_report.overall_passed
    assert result.execution_status.value in {"COMPLETED", "COMPLETED_WITH_LIMITATIONS"}


@pytest.mark.parametrize(
    "source,stage",
    [("explicit", "evidence_grounding"), ("inferred", "conditional_consistency")],
)
def test_no_case_folding_or_missing_rationale(source: str, stage: str) -> None:
    data = json.loads(manual_fixture(source))
    criterion = data["success_criteria"][1]
    if source == "explicit":
        criterion["text"] = "Numeric total_eur"
    else:
        criterion["rationale"] = None
    issues: list[ValidationIssue] = []
    with pytest.raises(ValidationError):
        parse_extraction(REQUEST, json.dumps(data), diagnostics=issues)
    assert len(issues) == 1 and issues[0].stage == stage
