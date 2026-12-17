"""General contract probes independent of benchmark reference answers."""

import json
from pathlib import Path

import pytest

from promptcompiler.compiler.compiler import compile_strategy
from promptcompiler.compiler.output_validator import validate_final_output
from promptcompiler.pir import PIR, Extraction, Requirement
from promptcompiler.routing.applicability import RoutingConfig
from promptcompiler.routing.features import extract_features
from promptcompiler.routing.router import AnalysisUsage, route_strategy


def explicit(text: str) -> Requirement:
    return Requirement(
        text=text, source="explicit", strength="mandatory", rationale=None
    )


def task(text: str, *checks: str, **fields: object) -> PIR:
    data: dict[str, object] = {k: () for k in Extraction.model_fields}
    data.update(
        primary_objective=explicit(text),
        original_instruction=text,
        schema_version="1.0",
        task_category="analysis",
        task_complexity="simple",
        verification_requirements=[
            {
                "text": check,
                "source": "inferred",
                "strength": "mandatory",
                "rationale": "Derived from the requested contract.",
            }
            for check in checks
        ],
    )
    data.update(fields)
    return PIR.model_validate_json(json.dumps(data, default=lambda r: r.model_dump()))


def test_count_without_merging_or_rewriting() -> None:
    must = explicit("Return JSON")
    prefer = must.model_copy(update={"strength": "preference"})
    other = explicit("return JSON")
    pir = task(
        "Return JSON and return JSON",
        explicit_constraints=[prefer, other],
        output_requirements=[must, must],
    )
    snapshot = pir.model_dump_json()
    features = extract_features(pir)
    assert (features.raw_constraint_count, features.raw_mandatory_constraint_count) == (
        4,
        3,
    )
    assert (
        features.distinct_constraint_count == features.mandatory_constraint_count == 2
    )
    assert set(features.mandatory_constraints) == {"Return JSON", "return JSON"}
    assert not features.preference_constraints
    assert pir.model_dump_json() == snapshot


def test_formatting_and_field_order_are_not_steps() -> None:
    text = "Extract id, title and score as JSON. Put id first, then title. No markdown fences."
    parts = [
        explicit(p)
        for p in (
            "Extract id, title and score",
            "as JSON",
            "Put id first",
            "then title",
            "No markdown fences",
        )
    ]
    pir = task(
        text, "Check JSON syntax", instructions=parts, explicit_constraints=parts[1:]
    )
    plan = route_strategy(pir, RoutingConfig(max_model_calls=2))
    assert plan.routing_status == "READY"
    assert plan.extracted_features.sequential_dependencies.value == "no"
    assert plan.extracted_features.decomposability.value == "no"
    assert plan.expected_model_call_range == (2, 2)
    assert "direct_prompting" in plan.selected_techniques


def test_genuine_dependency_and_independent_goals() -> None:
    first = "Compute the subtotal"
    second = "Use that result to calculate the tax"
    chain = task(
        f"{first}. {second}.", instructions=[explicit(first), explicit(second)]
    )
    assert "least_to_most" in route_strategy(chain).selected_techniques
    separate = task(
        "Summarize a report and list names",
        secondary_objectives=[explicit("list names")],
    )
    f = extract_features(separate)
    assert f.objective_relationships == "multi_objective_parallel"
    assert f.sequential_dependencies.value == "no"


@pytest.mark.parametrize(
    "value",
    [
        '"17"',
        "true",
        "false",
        "NaN",
        "Infinity",
        "-Infinity",
        "1e999",
        "null",
        "[]",
        "{}",
    ],
)
def test_strict_number(value: str) -> None:
    pir = task(
        "Return a JSON object with keys title and rating. rating must be numeric."
    )
    assert not validate_final_output(
        pir, '{"title":"abc","rating":' + value + "}"
    ).overall_passed


@pytest.mark.parametrize(
    "bad",
    [
        "{",
        "[]",
        "null",
        '{"name":"x"}',
        '{"name":"x","score":1,"score":2}',
        '{"name":"x","score":2,"nested":[NaN]}',
    ],
)
def test_strict_structure(bad: str) -> None:
    assert not validate_final_output(
        task("Return JSON with keys name and score."), bad
    ).overall_passed


def test_exact_and_permissive_contracts() -> None:
    output = '{"score":1.25,"label":"\x60\x60\x60","extra":1}'
    loose = task("Return JSON with keys label and score. Use numeric score.")
    assert validate_final_output(loose, output).overall_passed
    assert not validate_final_output(
        task("Return JSON with exactly the keys label and score."), output
    ).overall_passed
    assert not validate_final_output(
        task("Return JSON with keys label and score. No markdown fences."), output
    ).overall_passed
    assert not validate_final_output(task("Return a JSON object."), "[]").overall_passed
    assert validate_final_output(task("Return JSON."), "[]").overall_passed
    assert validate_final_output(
        task("Describe a JSON object in prose."), "Some prose."
    ).overall_passed


def test_source_matching_is_limited_to_literal_presence() -> None:
    pir = task(
        "Return JSON with keys city and country. Context: Paris, France.",
        "Check city appears verbatim in supplied context",
        available_context=["Paris, France"],
    )
    f = extract_features(pir)
    assert f.verification_obligations[0].mechanism == "source_grounding"
    assert not validate_final_output(
        pir, '{"city":"Lyon","country":"France"}'
    ).overall_passed
    assert validate_final_output(
        pir, '{"city":"Paris","country":"Unknown"}'
    ).overall_passed


def test_unknown_external_and_semantic_obligations() -> None:
    for check in (
        "Validate JSON schema against unspecified rules",
        "Check unknown_field is a number",
        "Perform the special review",
    ):
        plan = route_strategy(task("Return JSON with keys name and rank.", check))
        assert plan.routing_status == "INFEASIBLE"
        assert check in plan.extracted_features.unresolved_verification
    external = route_strategy(
        task("Return JSON.", "Verify against a live external database")
    )
    assert (
        external.extracted_features.verification_obligations[0].mechanism == "external"
    )
    assert (
        external.routing_status == "INFEASIBLE"
        or compile_strategy(
            task("Return JSON.", "Verify against a live external database"), external
        ).unsupported_operations
    )
    semantic = task("Summarize these observations.", "Verify factual accuracy")
    assert "chain_of_verification" in route_strategy(semantic).selected_techniques
    assert (
        route_strategy(semantic, RoutingConfig(max_model_calls=2)).routing_status
        == "INFEASIBLE"
    )


def test_ambiguous_contract_is_unresolved() -> None:
    plan = route_strategy(task("Return a JSON object with a numeric field."))
    assert (
        plan.routing_status == "INFEASIBLE"
        and plan.extracted_features.unresolved_verification
    )


def test_observed_usage_and_remaining_budget() -> None:
    pir = task(
        "Return JSON with keys name and score. Use numeric score.",
        "Validate JSON syntax",
        "Check score is a number",
    )
    observed = AnalysisUsage(attempts=1, reported_tokens=3545)
    strategy = route_strategy(
        pir, RoutingConfig(max_model_calls=2), observed_analysis=observed
    )
    compiled = compile_strategy(pir, strategy)
    assert (
        strategy.expected_model_call_range == compiled.estimated_model_calls == (2, 2)
    )
    for future, total in [
        (strategy.estimated_future_tokens, strategy.estimated_token_overhead),
        (compiled.estimated_future_tokens, compiled.estimated_tokens),
    ]:
        assert future and tuple(3545 + i for i in future) == total
    assert (
        route_strategy(
            pir, RoutingConfig(max_estimated_tokens=3500), observed_analysis=observed
        ).routing_status
        == "INFEASIBLE"
    )
    assert (
        route_strategy(
            pir,
            RoutingConfig(max_model_calls=2),
            observed_analysis=AnalysisUsage(attempts=2, reported_tokens=100),
        ).routing_status
        == "INFEASIBLE"
    )


def test_tight_token_cap_prunes_transform_and_keeps_local_checks() -> None:
    pir = task("Return JSON with keys city and area.", "Validate JSON syntax")
    plan = route_strategy(pir, RoutingConfig(max_estimated_tokens=3400))
    assert plan.selected_techniques == ("direct_prompting",)
    assert plan.estimated_token_overhead[1] <= 3400
    assert plan.extracted_features.verification_obligations[0].check == "json_syntax"
    assert not validate_final_output(pir, "{}").overall_passed


def test_combined_verification_preserves_uncovered_check() -> None:
    pir = task(
        "Return JSON with keys city and area.",
        "Validate JSON syntax",
        "Check factual accuracy",
    )
    plan = route_strategy(pir, RoutingConfig(max_model_calls=2))
    assert [o.mechanism for o in plan.extracted_features.verification_obligations] == [
        "structural",
        "semantic",
    ]
    assert plan.routing_status == "INFEASIBLE"
    assert plan.extracted_features.model_verification_required


def test_recovery_settings_unchanged() -> None:
    root = Path("experiments/configs")
    original = json.loads((root / "m5_recovery_diagnostic_v1.json").read_bytes())
    planned = json.loads((root / "m5_p1_recovery_v2.json").read_bytes())
    assert planned.pop("prompt_version") == "analyzer-v2"
    for key in ("description", "experiment_id"):
        original.pop(key)
        planned.pop(key)
    assert planned == original


def test_capture_preserves_factual_uncertainty() -> None:
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/pir_evidence_v2.json").read_bytes()
    )
    pir = PIR.model_validate_json(json.dumps(fixture["validated_pir"]))
    plan = route_strategy(pir, RoutingConfig(max_model_calls=5))
    f = plan.extracted_features
    assert (f.raw_constraint_count, f.distinct_constraint_count) == (6, 3)
    assert f.verification_is_mandatory and not f.model_verification_required
    assert [o.check for o in f.verification_obligations] == [
        "json_syntax",
        "numeric_type",
        "no_markdown_fences",
    ]
    assert all(
        o.covered and o.mechanism == "structural" for o in f.verification_obligations
    )
    report = validate_final_output(
        pir, '{"vendor_name":"Wrong","invoice_number":"Wrong","total_eur":-123}'
    )
    assert report.overall_passed
    assert report.unverifiable_semantically == tuple(
        r.text for r in pir.success_criteria[-3:]
    )
    assert any(
        c.check_name == "semantic_requirements"
        and c.status == "not_verifiable_deterministically"
        for c in report.checks
    )
