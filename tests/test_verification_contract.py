"""Regression tests for the shared verification contract, NL recognition, replay, and P1 diagnostics."""

import json
from pathlib import Path

import httpx
import pytest

from promptcompiler.api import create_app
from promptcompiler.compiler.output_validator import validate_final_output
from promptcompiler.compiler.service import PromptCompilerService
from promptcompiler.experiments.m5_runner import (
    BudgetedPacedProvider,
    GlobalBudgetConfig,
    GlobalExperimentState,
    M5ExperimentConfig,
    run_m5_experiment,
    run_p1_compiled,
)
from promptcompiler.experiments.pir_diagnostic import load_case
from promptcompiler.pir import PIR, Extraction, Requirement
from promptcompiler.providers.base import (
    Completion,
    FakeProvider,
    GenerationOptions,
    Usage,
)
from promptcompiler.routing.applicability import RoutingConfig
from promptcompiler.routing.features import extract_features
from promptcompiler.routing.router import RoutingStatus, route_strategy
from promptcompiler.verification import (
    VerificationDiagnostic,
    classify,
    obligation_diagnostic,
    output_contract,
)

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = json.loads((ROOT / "tests/fixtures/pir_evidence_v2.json").read_bytes())
RECOVERY = M5ExperimentConfig.model_validate_json(
    (ROOT / "experiments/configs/m5_p1_recovery_v2.json").read_bytes()
)


def _req(text: str, *, strength: str = "mandatory") -> Requirement:
    return Requirement(
        text=text,
        source="explicit",
        strength=strength,  # type: ignore[arg-type]
        rationale=None,
    )


def _make_pir(instruction: str, *checks: str, **fields: object) -> PIR:
    data: dict[str, object] = {k: () for k in Extraction.model_fields}
    data.update(
        primary_objective=_req(instruction),
        original_instruction=instruction,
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


def _synthetic_live_wording_pir() -> PIR:
    """Synthetic variation of captured analyzer-v2 PIR using exact live m5-p1-recovery-v2 wording."""
    pir_data = dict(CAPTURE["validated_pir"])
    pir_data["verification_requirements"] = [
        {
            "text": text,
            "source": "inferred",
            "strength": "mandatory",
            "rationale": "Synthetic variation using exact verification strings from m5-p1-recovery-v2.",
        }
        for text in (
            "Validate that the output parses as a JSON object.",
            "Verify that the 'total_eur' field is a number.",
            "Check that the output string does not contain markdown fence characters.",
        )
    ]
    return PIR.model_validate_json(json.dumps(pir_data))


@pytest.mark.parametrize(
    ("requirement_text", "expected_category", "expected_check"),
    [
        ("Validate that the output parses as JSON.", "json_syntax", "json_syntax"),
        ("Ensure the response is valid JSON.", "json_syntax", "json_syntax"),
        ("Confirm JSON syntax.", "json_syntax", "json_syntax"),
        (
            "  ASSERT   that  the   result  parses as  JSON . ",
            "json_syntax",
            "json_syntax",
        ),
        (
            "Validate that the output parses as a JSON object.",
            "json_object",
            "json_object",
        ),
        ("Ensure the response is a valid JSON object.", "json_object", "json_object"),
        (
            "Check that the result string must be a raw JSON object.",
            "json_object",
            "json_object",
        ),
        ("Make sure that the output is a JSON object.", "json_object", "json_object"),
        (
            "Check that the output does not contain markdown fence characters.",
            "prohibited_literal",
            "no_markdown_fences",
        ),
        (
            "Check that the output string does not contain markdown fence characters.",
            "prohibited_literal",
            "no_markdown_fences",
        ),
        (
            "Verify the response text has no markdown code fence delimiters.",
            "prohibited_literal",
            "no_markdown_fences",
        ),
        (
            "Ensure no markdown fence blocks are present.",
            "prohibited_literal",
            "no_markdown_fences",
        ),
    ],
)
def test_bounded_nl_json_and_fence_variations(
    requirement_text: str,
    expected_category: str,
    expected_check: str,
) -> None:
    pir = _make_pir(
        "Extract CustomerCode and unit_price_2 as a raw JSON object with numeric unit_price_2 and zero markdown fences.",
        requirement_text,
    )
    contract = output_contract(pir)
    ob = classify(pir.verification_requirements[0], contract, pir)
    assert ob.covered is True
    assert ob.mechanism == "structural"
    assert ob.category == expected_category
    assert ob.check == expected_check


@pytest.mark.parametrize(
    ("field_name", "requirement_text"),
    [
        ("total_eur", "Check that total_eur is a number."),
        ("total_eur", "Verify that the 'total_eur' field is a number."),
        ("total_eur", "Ensure the total_eur value is numeric."),
        ("CustomerCode", 'Confirm that the "CustomerCode" key is a JSON number.'),
        ("unit_price_2", "Assert that the value of `unit_price_2` must be numeric."),
        (
            "tax-rate",
            "  VALIDATE   whether  the   'tax-rate'   PROPERTY   is  NUMERIC  type . ",
        ),
        ("x", "Make sure x field has a numeric value."),
        ("AmountDue", "Ensure numeric field 'AmountDue'."),
    ],
)
def test_bounded_nl_numeric_field_variations_arbitrary_identifiers(
    field_name: str, requirement_text: str
) -> None:
    pir = _make_pir(
        f"Extract title and {field_name} as a raw JSON object where {field_name} is numeric.",
        requirement_text,
    )
    contract = output_contract(pir)
    assert field_name in contract.numbers
    ob = classify(pir.verification_requirements[0], contract, pir)
    assert ob.covered is True
    assert ob.mechanism == "structural"
    assert ob.category == "field_type"
    assert ob.check == "numeric_type"
    assert ob.field == field_name
    assert ob.expected_type == "number"

    # Consistency check: validator enforces this exact numeric field contract
    assert validate_final_output(
        pir, json.dumps({"title": "ok", field_name: 42.5})
    ).overall_passed
    assert not validate_final_output(
        pir, json.dumps({"title": "ok", field_name: "42.5"})
    ).overall_passed
    assert not validate_final_output(
        pir, json.dumps({"title": "ok", field_name: True})
    ).overall_passed


def test_json_syntax_vs_json_object_and_exact_keys_fail_closed() -> None:
    # Contract specifies JSON generally (array permitted), NOT JSON object
    json_only_pir = _make_pir(
        "Return valid JSON.", "Validate that the output parses as JSON."
    )
    plan_ok = route_strategy(json_only_pir)
    assert plan_ok.routing_status == RoutingStatus.READY
    assert validate_final_output(json_only_pir, "[1, 2]").overall_passed

    # Asking to verify JSON object when contract does not guarantee object -> fail-closed
    mismatch_pir = _make_pir(
        "Return valid JSON.", "Validate that the output parses as a JSON object."
    )
    plan_mismatch = route_strategy(mismatch_pir)
    assert plan_mismatch.routing_status == RoutingStatus.INFEASIBLE
    assert plan_mismatch.extracted_features.verification_obligations[0].covered is False

    # Exact key set contract
    exact_pir = _make_pir(
        "Return a JSON object containing only keys alpha and beta.",
        "Verify the JSON object contains only keys alpha and beta.",
    )
    exact_ob = extract_features(exact_pir).verification_obligations[0]
    assert exact_ob.category == "exact_key_set"
    assert exact_ob.fields == ("alpha", "beta")
    assert exact_ob.covered is True
    assert validate_final_output(exact_pir, '{"alpha": 1, "beta": 2}').overall_passed
    assert not validate_final_output(
        exact_pir, '{"alpha": 1, "beta": 2, "gamma": 3}'
    ).overall_passed

    # Exact key check on permissive contract fails closed
    permissive_exact_check = _make_pir(
        "Return a JSON object with keys alpha and beta.",
        "Verify the JSON object contains only keys alpha and beta.",
    )
    assert (
        extract_features(permissive_exact_check).verification_obligations[0].covered
        is False
    )


def test_prohibited_literal_contract_shared_between_routing_and_validator() -> None:
    pir = _make_pir(
        "Return a JSON object with keys city and note. Must not include 'SECRET_TOKEN'.",
        "Check that the output does not contain 'SECRET_TOKEN'.",
        explicit_constraints=[_req("Must not include 'SECRET_TOKEN'")],
    )
    feats = extract_features(pir)
    ob = feats.verification_obligations[0]
    assert ob.covered is True
    assert ob.mechanism == "structural"
    assert ob.category == "prohibited_literal"
    assert ob.prohibited_content == "SECRET_TOKEN"
    assert not validate_final_output(
        pir, '{"city": "Oslo", "note": "contains SECRET_TOKEN"}'
    ).overall_passed
    assert validate_final_output(
        pir, '{"city": "Oslo", "note": "clean"}'
    ).overall_passed
    diag = obligation_diagnostic(ob)
    assert diag.category == "prohibited_literal"
    assert diag.contract_parameters["prohibited_content"] == "SECRET_TOKEN"


def test_required_keys_and_source_grounding_variations_match_validator() -> None:
    pir = _make_pir(
        "Extract customer_id and city_name as a JSON object from note: Berlin depot.",
        "Verify that the 'city_name' field is present.",
        "Check that the 'city_name' field appears verbatim in the supplied context.",
        available_context=["Berlin depot"],
    )
    feats = extract_features(pir)
    rk_ob, sg_ob = feats.verification_obligations
    assert rk_ob.category == "required_keys"
    assert rk_ob.fields == ("city_name",)
    assert rk_ob.covered is True
    assert sg_ob.category == "source_grounding"
    assert sg_ob.field == "city_name"
    assert sg_ob.covered is True
    assert validate_final_output(
        pir, '{"customer_id": "C-1", "city_name": "Berlin"}'
    ).overall_passed
    assert not validate_final_output(
        pir, '{"customer_id": "C-1", "city_name": "Munich"}'
    ).overall_passed
    assert not validate_final_output(pir, '{"customer_id": "C-1"}').overall_passed


@pytest.mark.parametrize(
    ("requirement_text", "expected_mechanism", "expected_covered"),
    [
        ("Verify that the monetary amount is factually correct.", "semantic", True),
        (
            "Verify that the extracted information matches an unavailable source.",
            "external",
            False,
        ),
        (
            "Verify that a JSON field contains a medically accurate recommendation.",
            "semantic",
            True,
        ),
        ("Verify that an external claim is true.", "external", False),
        ("Verify an unspecified property.", "unknown", False),
        ("Check unknown_field is a number.", "unknown", False),
        ("Check that amount is positive and valid.", "unknown", False),
        ("Verify that amount is valid.", "unknown", False),
    ],
)
def test_fail_closed_negative_recognition(
    requirement_text: str, expected_mechanism: str, expected_covered: bool
) -> None:
    pir = _make_pir(
        "Extract amount as a raw JSON object with numeric amount.",
        requirement_text,
    )
    plan = route_strategy(pir, RoutingConfig(max_model_calls=8))
    ob = plan.extracted_features.verification_obligations[0]
    assert ob.mechanism == expected_mechanism
    assert ob.covered is expected_covered
    assert ob.mechanism != "structural"
    assert "direct_prompting" not in plan.selected_techniques
    if not expected_covered:
        assert plan.routing_status == RoutingStatus.INFEASIBLE
        assert ob.unresolved_reason
    else:
        assert "chain_of_verification" in plan.selected_techniques
        rep = validate_final_output(pir, '{"amount": 100}')
        assert requirement_text in rep.unverifiable_semantically


async def test_replay_original_and_synthetic_live_wording_complete_in_five_calls() -> (
    None
):
    class _TwoCallRecoveryProvider(FakeProvider):
        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object],
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            if self.calls:
                self.result = Completion(
                    '{"vendor_name":"Northwind Freight","invoice_number":"INV-4092","total_eur":1280}',
                    Usage(prompt_tokens=180, completion_tokens=40),
                    finish_reason="stop",
                )
            return await super().complete(system, user, schema, options=options)

    # 1. Synthetic live-wording PIR routing & validation replay
    syn_pir = _synthetic_live_wording_pir()
    syn_plan = route_strategy(syn_pir, RoutingConfig(max_model_calls=5))
    assert syn_plan.routing_status == RoutingStatus.READY
    assert syn_plan.selected_techniques == ("direct_prompting", "contrastive_prompting")
    assert syn_plan.expected_model_call_range == (2, 2)
    assert all(
        ob.covered and ob.mechanism == "structural"
        for ob in syn_plan.extracted_features.verification_obligations
    )

    # 2. Replay BOTH original fixture and synthetic live wording via PromptCompilerService + P1
    _, case = load_case()
    syn_ext = json.loads(CAPTURE["raw_completion"])
    syn_ext["verification_requirements"] = [
        {
            "text": text,
            "source": "inferred",
            "strength": "mandatory",
            "rationale": "Synthetic variation using exact verification strings from m5-p1-recovery-v2.",
        }
        for text in (
            "Validate that the output parses as a JSON object.",
            "Verify that the 'total_eur' field is a number.",
            "Check that the output string does not contain markdown fence characters.",
        )
    ]
    syn_raw_completion = json.dumps(syn_ext)

    for label, analysis_json in (
        ("original_capture", CAPTURE["raw_completion"]),
        ("synthetic_live_wording", syn_raw_completion),
    ):
        provider = _TwoCallRecoveryProvider(
            Completion(
                analysis_json,
                Usage.model_validate(CAPTURE["usage"]),
                finish_reason="stop",
            )
        )
        paced = BudgetedPacedProvider(
            provider,
            GlobalExperimentState(
                RECOVERY.global_budget.model_copy(update={"min_spacing_seconds": 0.0})
            ),
        )
        record = await run_p1_compiled(
            run_idx=1,
            case=case,
            paced_provider=paced,
            cfg=RECOVERY,
            service=PromptCompilerService(),
        )
        assert record.execution_status == "COMPLETED", label
        assert record.usage.actual_provider_attempts == 2, label
        assert record.selected_techniques == (
            "direct_prompting",
            "contrastive_prompting",
        )
        assert record.failure_reason is None
        assert record.captured_pir_diagnostic_path is None


async def test_failed_p1_diagnostics_and_opt_in_capture_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, case = load_case()
    monkeypatch.chdir(tmp_path)
    rejected_pir = _make_pir(
        case.original_instruction,
        "Verify an unspecified property with secret gsk_never_leak_this.",
    )
    pir_json = Extraction.model_validate(
        {k: getattr(rejected_pir, k) for k in Extraction.model_fields}
    ).model_dump_json()

    # 1. Default config (capture_rejected_pir_diagnostics=False): retains sanitized diagnostics in record, writes no file
    provider_default = FakeProvider(
        Completion(
            pir_json,
            Usage(prompt_tokens=100, completion_tokens=50),
            finish_reason="stop",
        )
    )
    paced_default = BudgetedPacedProvider(
        provider_default,
        GlobalExperimentState(
            GlobalBudgetConfig(min_spacing_seconds=0.0, max_attempts=5)
        ),
    )
    cfg_default = RECOVERY.model_copy(
        update={
            "global_budget": GlobalBudgetConfig(
                min_spacing_seconds=0.0, max_attempts=5
            ),
        }
    )
    rec_default = await run_p1_compiled(
        run_idx=1,
        case=case,
        paced_provider=paced_default,
        cfg=cfg_default,
        service=PromptCompilerService(),
        diagnostic_dir=tmp_path / "diag_default",
    )
    assert rec_default.execution_status == "INFEASIBLE"
    assert rec_default.last_successful_stage == "pir_validation"
    assert len(rec_default.verification_diagnostics) == 1
    diag = VerificationDiagnostic.model_validate(
        rec_default.verification_diagnostics[0]
    )
    assert diag.category == "unknown"
    assert diag.covered is False
    assert diag.unresolved_reason
    assert "gsk_never_leak_this" not in diag.model_dump_json()
    assert rec_default.captured_pir_diagnostic_path is None
    assert not (tmp_path / "diag_default").exists()

    # 2. Opt-in capture enabled via run_m5_experiment writes sanitized local diagnostic file
    cfg_optin = cfg_default.model_copy(
        update={"capture_rejected_pir_diagnostics": True}
    )
    provider_optin = FakeProvider(
        Completion(
            pir_json,
            Usage(prompt_tokens=100, completion_tokens=50),
            finish_reason="stop",
        )
    )
    summary = await run_m5_experiment(
        cfg_optin,
        approve_live=True,
        provider=provider_optin,
        results_root=tmp_path / "results",
        diagnostic_dir=tmp_path / "diag_optin",
    )
    run_dir = Path(str(summary["run_dir"]))
    raw_line = (
        (run_dir / "raw_results.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    raw_rec = json.loads(raw_line)
    assert raw_rec["last_successful_stage"] == "pir_validation"
    cap_path = Path(raw_rec["captured_pir_diagnostic_path"])
    assert cap_path.is_file()
    cap_data = json.loads(cap_path.read_text(encoding="utf-8"))
    assert cap_data["last_successful_stage"] == "pir_validation"
    assert cap_data["verification_diagnostics"][0]["category"] == "unknown"
    assert "gsk_never_leak_this" not in cap_path.read_text(encoding="utf-8")

    # 3. Public API must still reject local_capture and never expose raw diagnostic paths
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=create_app(FakeProvider(Completion(pir_json)))
        ),
        base_url="http://local",
    ) as client:
        bad = await client.post(
            "/api/v1/execute", json={"instruction": "hi", "local_capture": True}
        )
        assert bad.status_code == 422
        resp = await client.post(
            "/api/v1/execute", json={"instruction": case.original_instruction}
        )
        assert resp.status_code == 200
        assert "captured_pir_diagnostic_path" not in resp.text
