import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from promptcompiler.compiler import (
    ExecuteRequest,
    PromptCompilerService,
    RuntimeStatus,
    compile_strategy,
)
from promptcompiler.compiler.demonstrations import (
    SimulationFakeProvider,
    run_all_demonstrations,
)
from promptcompiler.config import Settings
from promptcompiler.engine.context import ContextExecutionError, ExecutionContext
from promptcompiler.engine.contracts import (
    BudgetConsumption,
    ExecutionBudget,
    PromptMessage,
    StageOutputTokenLimits,
)
from promptcompiler.experiments.m5_dataset import (
    M5BenchmarkDataset,
    load_m5_dataset,
    select_m5_cases,
    verify_dataset_isolation,
)
from promptcompiler.experiments.m5_metrics import (
    M5RunRecord,
    build_blind_review_artifacts,
    evaluate_m5_run,
    summarize_mode_results,
)
from promptcompiler.experiments.m5_runner import (
    BudgetedPacedProvider,
    GlobalBudgetConfig,
    GlobalBudgetStopError,
    GlobalExperimentState,
    LiveApprovalRequiredError,
    M5ExperimentConfig,
    main,
    plan_m5_experiment,
    run_b0_raw_direct,
    run_b1_structured_direct,
    run_m5_experiment,
    run_p1_compiled,
)
from promptcompiler.providers.base import (
    Completion,
    FakeProvider,
    GenerationOptions,
    RateLimitError,
    Usage,
)
from promptcompiler.providers.groq import GroqProvider
from promptcompiler.routing import RoutingConfig, route_strategy


def _pilot_dispatcher() -> dict[str, object]:
    ext_map = {
        "train station": json.dumps(
            {
                "primary_objective": {
                    "text": "Translate 'Where is the nearest train station?' into Spanish",
                    "source": "explicit",
                    "strength": "mandatory",
                    "rationale": None,
                },
                "secondary_objectives": [],
                "instructions": [
                    {
                        "text": "Translate 'Where is the nearest train station?' into Spanish cleanly, using at most 12 words.",
                        "source": "explicit",
                        "strength": "mandatory",
                        "rationale": None,
                    }
                ],
                "task_category": "writing",
                "task_complexity": "simple",
                "input_requirements": [],
                "available_context": [],
                "explicit_constraints": [
                    {
                        "text": "using at most 12 words.",
                        "source": "explicit",
                        "strength": "mandatory",
                        "rationale": None,
                    }
                ],
                "inferred_constraints": [],
                "output_requirements": [],
                "success_criteria": [],
                "ambiguities": [],
                "contradictions": [],
                "assumptions": [],
                "verification_requirements": [],
                "required_external_capabilities": [],
                "execution_budget_preferences": [],
            }
        ),
        "Northwind Freight": json.dumps(
            {
                "primary_objective": {
                    "text": "Extract vendor_name, invoice_number, and total_eur",
                    "source": "explicit",
                    "strength": "mandatory",
                    "rationale": None,
                },
                "secondary_objectives": [],
                "instructions": [
                    {
                        "text": "Extract vendor_name, invoice_number, and total_eur as a raw JSON object with numeric total_eur and zero markdown fences",
                        "source": "explicit",
                        "strength": "mandatory",
                        "rationale": None,
                    }
                ],
                "task_category": "analysis",
                "task_complexity": "simple",
                "input_requirements": [],
                "available_context": [
                    "Northwind Freight issued invoice INV-4092 for 1280 EUR payable net 30."
                ],
                "explicit_constraints": [
                    {
                        "text": "zero markdown fences",
                        "source": "explicit",
                        "strength": "mandatory",
                        "rationale": None,
                    }
                ],
                "inferred_constraints": [],
                "output_requirements": [
                    {
                        "text": "raw JSON object with numeric total_eur",
                        "source": "explicit",
                        "strength": "mandatory",
                        "rationale": None,
                    }
                ],
                "success_criteria": [],
                "ambiguities": [],
                "contradictions": [],
                "assumptions": [],
                "verification_requirements": [],
                "required_external_capabilities": [],
                "execution_budget_preferences": [],
            }
        ),
        "warehouse": json.dumps(
            {
                "primary_objective": {
                    "text": "Calculate the remaining sensor count and gross revenue in USD",
                    "source": "explicit",
                    "strength": "mandatory",
                    "rationale": None,
                },
                "secondary_objectives": [],
                "instructions": [
                    {
                        "text": "Calculate the remaining sensor count and gross revenue in USD",
                        "source": "explicit",
                        "strength": "mandatory",
                        "rationale": None,
                    }
                ],
                "task_category": "analysis",
                "task_complexity": "moderate",
                "input_requirements": [],
                "available_context": [],
                "explicit_constraints": [],
                "inferred_constraints": [],
                "output_requirements": [
                    {
                        "text": "output JSON with keys remaining_units and gross_revenue_usd.",
                        "source": "explicit",
                        "strength": "mandatory",
                        "rationale": None,
                    }
                ],
                "success_criteria": [],
                "ambiguities": [],
                "contradictions": [],
                "assumptions": [],
                "verification_requirements": [],
                "required_external_capabilities": [],
                "execution_budget_preferences": [],
            }
        ),
    }

    def _handle_extraction(_idx: int, _sys: str, usr: str) -> str:
        for k, v in ext_map.items():
            if k in usr:
                return v
        return ext_map["train station"]

    def _handle_generation(_idx: int, _sys: str, usr: str) -> str:
        if "Northwind Freight" in usr:
            return json.dumps(
                {
                    "vendor_name": "Northwind Freight",
                    "invoice_number": "INV-4092",
                    "total_eur": 1280,
                }
            )
        if "warehouse" in usr:
            return json.dumps({"remaining_units": 330, "gross_revenue_usd": 1320})
        return "¿Dónde está la estación de tren más cercana?"

    return {
        "Extraction": _handle_extraction,
        "ExecutionPlanArtifact": json.dumps(
            {
                "variables_and_inputs": ["crates1=18*12", "crates2=7*20", "faulty=26"],
                "ordered_steps": [
                    "Calculate total packed units = 216 + 140 = 356",
                    "Subtract 26 faulty = 330, multiply by 4 = 1320",
                ],
                "constraint_checks": [
                    "output JSON with keys remaining_units and gross_revenue_usd."
                ],
            }
        ),
        "RefinementFeedback": json.dumps(
            {
                "actionable_issues": [],
                "missing_constraints": [],
                "stop_recommended": True,
                "rationale": "Output matches JSON constraints.",
            }
        ),
        "task_input": _handle_generation,
        "validated_execution_plan": json.dumps(
            {"remaining_units": 330, "gross_revenue_usd": 1320}
        ),
    }


def test_m5_dataset_validation_and_isolation() -> None:
    ds = load_m5_dataset()
    assert len([c for c in ds.cases if c.split == "dev"]) >= 3
    assert len([c for c in ds.cases if c.split == "held_out"]) == 10
    assert verify_dataset_isolation(ds) == []

    # Duplicate instruction against curated few-shot library must fail isolation check
    bad_case = ds.cases[0].model_copy(
        update={
            "id": "m5-dup-1",
            "original_instruction": "Translate 'See you tomorrow' into French.",
        }
    )
    bad_ds = M5BenchmarkDataset(
        description="dup test",
        cases=(*ds.cases, bad_case),
    )
    errs = verify_dataset_isolation(bad_ds)
    assert any("few-shot" in e.lower() for e in errs)


async def test_m5_baseline_isolation_and_fair_context() -> None:
    ds = load_m5_dataset()
    case = select_m5_cases(ds, split="dev", case_ids=("m5-dev-02",))[0]
    cfg = M5ExperimentConfig(experiment_id="iso-test", split="dev")

    b0_prov = SimulationFakeProvider(
        default_text='{"vendor_name":"Northwind Freight","invoice_number":"INV-4092","total_eur":1280}'
    )
    b0_state = GlobalExperimentState(config=GlobalBudgetConfig(min_spacing_seconds=0.0))
    b0_paced = BudgetedPacedProvider(b0_prov, b0_state)
    b0_res = await run_b0_raw_direct(
        run_idx=1, case=case, paced_provider=b0_paced, cfg=cfg
    )
    assert b0_res.usage.actual_provider_attempts == 1
    assert "Protected Constraint Envelope" not in b0_prov.calls[0][0]
    assert "Billing Notice" in b0_prov.calls[0][1]

    b1_prov = SimulationFakeProvider(
        dispatcher=_pilot_dispatcher(),
        default_text='{"vendor_name":"Northwind Freight","invoice_number":"INV-4092","total_eur":1280}',
    )
    b1_state = GlobalExperimentState(config=GlobalBudgetConfig(min_spacing_seconds=0.0))
    b1_paced = BudgetedPacedProvider(b1_prov, b1_state)
    b1_res = await run_b1_structured_direct(
        run_idx=2, case=case, paced_provider=b1_paced, cfg=cfg
    )
    assert b1_res.usage.actual_provider_attempts == 2
    assert "Protected Constraint Envelope" in b1_prov.calls[1][0]
    assert "Billing Notice" in b1_prov.calls[1][1]


def test_m5_objective_and_constraint_evaluation_and_failure_separation() -> None:
    ds = load_m5_dataset()
    case_arith = select_m5_cases(ds, split="dev", case_ids=("m5-dev-03",))[0]
    case_write = select_m5_cases(ds, split="dev", case_ids=("m5-dev-04",))[0]
    zero_usage = BudgetConsumption(
        reserved_requests=1,
        actual_provider_attempts=1,
        logical_calls=1,
        estimated_input_tokens=50,
        reported_prompt_tokens=None,
        reported_completion_tokens=None,
        reported_total_tokens=None,
        calls_with_usage=0,
        calls_missing_usage=1,
    )

    ok_arith = M5RunRecord(
        run_index=1,
        case_id=case_arith.id,
        task_type=case_arith.task_type,
        mode="P1",
        model="fake",
        simulated=True,
        started_utc="2026-01-01T00:00:00Z",
        finished_utc="2026-01-01T00:00:01Z",
        latency_seconds=0.5,
        execution_status="COMPLETED",
        final_output=json.dumps({"remaining_units": 330, "gross_revenue_usd": 1320}),
        usage=zero_usage,
    )
    ev_ok = evaluate_m5_run(case_arith, ok_arith)
    assert ev_ok.objective_correctness_passed is True
    assert ev_ok.constraint_adherence_passed is True
    assert ev_ok.calls_missing_usage == 1

    # Provider failure is excluded from conditional objective quality denominators
    fail_arith = ok_arith.model_copy(
        update={
            "mode": "B0",
            "execution_status": "PROVIDER_FAILED",
            "provider_failed": True,
            "final_output": None,
        }
    )
    ev_fail = evaluate_m5_run(case_arith, fail_arith)
    assert ev_fail.end_to_end_completed is False
    assert ev_fail.objective_correctness_passed is None
    assert ev_fail.constraint_adherence_passed is None
    summary_b0 = summarize_mode_results("B0", (ev_fail,))
    assert summary_b0.end_to_end_success_rate == 0.0
    assert summary_b0.objective_correctness_rate is None
    assert summary_b0.provider_failures == 1

    # Prohibited literal fails constraint check
    bad_write = ok_arith.model_copy(
        update={
            "case_id": case_write.id,
            "task_type": case_write.task_type,
            "final_output": "Use Redis to cache socket connections cleanly.",
        }
    )
    ev_bad_w = evaluate_m5_run(case_write, bad_write)
    assert ev_bad_w.constraint_adherence_passed is False


def test_m5_blind_review_randomization_and_pilot_plan() -> None:
    ds = load_m5_dataset()
    pilot_cfg = M5ExperimentConfig.model_validate_json(
        Path("experiments/configs/m5_pilot_v1.json").read_text(encoding="utf-8")
    )
    pilot_cases = select_m5_cases(
        ds, split=pilot_cfg.split, case_ids=pilot_cfg.case_ids
    )
    plan = plan_m5_experiment(pilot_cfg, pilot_cases)
    assert plan["planned_runs"] == 9
    assert plan["worst_case_total_http_attempts"] == 25
    assert plan["fits_global_attempt_ceiling"] is True

    # Dry run via CLI succeeds with zero provider calls
    assert (
        main(
            [
                "--config",
                "experiments/configs/m5_pilot_v1.json",
                "--dry-run",
            ]
        )
        == 0
    )

    stub_usage = BudgetConsumption(
        reserved_requests=1,
        actual_provider_attempts=1,
        logical_calls=1,
        estimated_input_tokens=40,
        reported_prompt_tokens=10,
        reported_completion_tokens=10,
        reported_total_tokens=20,
        calls_with_usage=1,
        calls_missing_usage=0,
    )
    recs = tuple(
        M5RunRecord(
            run_index=i,
            case_id=c.id,
            task_type=c.task_type,
            mode=m,  # type: ignore[arg-type]
            model="fake",
            simulated=True,
            started_utc="t0",
            finished_utc="t1",
            latency_seconds=0.1,
            execution_status="COMPLETED",
            final_output=f"out-{c.id}-{m}",
            usage=stub_usage,
        )
        for i, (c, m) in enumerate(
            ((c, m) for c in pilot_cases for m in ("B0", "B1", "P1")), start=1
        )
    )
    pkg1, map1 = build_blind_review_artifacts(
        experiment_id="p1", seed=42, cases=pilot_cases, runs=recs
    )
    pkg2, map2 = build_blind_review_artifacts(
        experiment_id="p1", seed=42, cases=pilot_cases, runs=recs
    )
    assert pkg1 == pkg2
    assert map1 == map2
    pkg_json = pkg1.model_dump_json()
    assert '"B0"' not in pkg_json and '"B1"' not in pkg_json and '"P1"' not in pkg_json
    assert all(item.review_status == "pending" for item in pkg1.cases)


async def test_m5_global_budget_pacing_and_early_stop() -> None:
    fake_clock = {"now": 100.0}
    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        fake_clock["now"] += sec

    state = GlobalExperimentState(
        config=GlobalBudgetConfig(
            max_attempts=4,
            max_cumulative_tokens=500,
            max_runtime_seconds=100.0,
            min_spacing_seconds=10.0,
            max_consecutive_rate_limits=2,
        ),
        clock_fn=lambda: fake_clock["now"],
        sleep_fn=fake_sleep,
    )

    class _SeqFake(FakeProvider):
        def __init__(self) -> None:
            super().__init__(Completion(content="ok"))
            self.seq: list[Completion | RateLimitError] = [
                Completion(
                    content="ok1",
                    usage=Usage(
                        prompt_tokens=50, completion_tokens=50, total_tokens=100
                    ),
                ),
                RateLimitError(
                    "429 a", status_code=429, rate_limit_headers={"retry-after": "15"}
                ),
                RateLimitError("429 b", status_code=429, rate_limit_headers={}),
            ]

        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object],
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            self.calls.append((system, user, schema))
            item = self.seq.pop(0)
            if isinstance(item, RateLimitError):
                raise item
            return item

    paced = BudgetedPacedProvider(_SeqFake(), state)
    c1 = await paced.complete("s", "u", {})
    assert c1.content == "ok1"
    with pytest.raises(RateLimitError):
        await paced.complete("s", "u", {})
    # Respects min_spacing=10.0 before second call
    assert sleeps[0] == pytest.approx(10.0)
    with pytest.raises(RateLimitError):
        await paced.complete("s", "u", {})
    # Second wait honors Retry-After=15 (>= 10s spacing)!
    assert sleeps[1] == pytest.approx(15.0)
    assert state.early_stop_reason is not None
    with pytest.raises(GlobalBudgetStopError):
        await paced.complete("s", "u", {})


async def test_m5_partial_persistence_resume_and_live_gate(tmp_path: Path) -> None:
    load_m5_dataset()
    cfg = M5ExperimentConfig(
        experiment_id="m5-resume-test",
        split="dev",
        case_ids=("m5-dev-01", "m5-dev-02"),
        modes=("B0", "B1", "P1"),
        retries=0,
        seed=7,
        global_budget=GlobalBudgetConfig(
            max_attempts=25,
            min_spacing_seconds=0.0,
            max_consecutive_rate_limits=2,
        ),
    )

    # Zero automatic live calls when approve_live=False
    with pytest.raises(LiveApprovalRequiredError):
        await run_m5_experiment(
            cfg, dry_run=False, approve_live=False, results_root=tmp_path
        )

    # First run with fake provider completes all 6 runs cleanly
    prov = SimulationFakeProvider(
        dispatcher=_pilot_dispatcher(),
        default_text="¿Dónde está la estación de tren más cercana?",
    )
    out = await run_m5_experiment(
        cfg,
        provider=prov,
        results_root=tmp_path,
    )
    run_dir = Path(str(out["run_dir"]))
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "report.md").is_file()
    assert (run_dir / "blind_review.json").is_file()
    assert (run_dir / "blind_mapping.json").is_file()
    calls_first = len(prov.calls)
    assert calls_first == out["global_attempts_used"]

    # Resume on same directory issues ZERO duplicate calls
    prov2 = SimulationFakeProvider(dispatcher=_pilot_dispatcher())
    out_resumed = await run_m5_experiment(
        cfg,
        provider=prov2,
        resume_dir=run_dir,
    )
    assert len(prov2.calls) == 0
    assert out_resumed["global_attempts_used"] == calls_first


async def test_m5_reconciled_m4_call_accounting() -> None:
    demos = await run_all_demonstrations()
    by_id = {d.demo_id: d.response for d in demos}

    # demo-04: 1 analysis + 1 decompose + 2 subproblems + 5 candidates (budget default max_candidate_generations=5) = 9
    d4 = by_id["demo-04-self-consistency-math"]
    assert d4.usage.actual_provider_attempts == 9
    assert d4.usage.logical_calls == 9
    assert len(d4.trace.stages) == 8  # post-analysis stages

    # demo-05: refine_apply skipped cleanly when feedback returns stop_recommended=True -> 5 total calls
    d5 = by_id["demo-05-meta-contrastive-self-refine"]
    assert d5.usage.actual_provider_attempts == 5
    assert [s.stage_id for s in d5.trace.stages] == [
        "meta_generate_prompt",
        "create_plan",
        "execute_plan",
        "refine_feedback.1",
    ]

    # demo-06: standalone CoVe does not fabricate an eliminated duplicate initial draft call
    d6 = by_id["demo-06-cove-supplied-context"]
    assert d6.compiled_plan is not None
    assert d6.compiled_plan.optimization_report.before_estimated_calls == (5, 8)
    assert d6.compiled_plan.optimization_report.after_estimated_calls == (5, 8)
    assert d6.compiled_plan.optimization_report.eliminated_redundant_operations == ()


async def test_m5_stage_specific_output_token_limits() -> None:
    ds = load_m5_dataset()
    case_arith = select_m5_cases(ds, split="dev", case_ids=("m5-dev-03",))[0]
    limits = StageOutputTokenLimits(
        pir_analysis=2048,
        structured_intermediate=1536,
        verification_answer=512,
        feedback=768,
        final_answer=600,
    )
    cfg = M5ExperimentConfig(
        experiment_id="stage-limits-test",
        split="dev",
        case_ids=("m5-dev-03",),
        modes=("B0", "B1", "P1"),
        stage_output_limits=limits,
        global_budget=GlobalBudgetConfig(min_spacing_seconds=0.0),
    )

    # B0 final answer cap == 600
    prov_b0 = SimulationFakeProvider(
        default_text=json.dumps({"remaining_units": 330, "gross_revenue_usd": 1320})
    )
    paced_b0 = BudgetedPacedProvider(
        prov_b0, GlobalExperimentState(config=cfg.global_budget)
    )
    await run_b0_raw_direct(
        run_idx=1, case=case_arith, paced_provider=paced_b0, cfg=cfg
    )
    assert prov_b0.call_options[0] is not None
    assert prov_b0.call_options[0].max_output_tokens == 600

    # B1 pir_analysis == 2048, final direct == 600
    prov_b1 = SimulationFakeProvider(
        dispatcher=_pilot_dispatcher(),
        default_text=json.dumps({"remaining_units": 330, "gross_revenue_usd": 1320}),
    )
    paced_b1 = BudgetedPacedProvider(
        prov_b1, GlobalExperimentState(config=cfg.global_budget)
    )
    await run_b1_structured_direct(
        run_idx=2, case=case_arith, paced_provider=paced_b1, cfg=cfg
    )
    assert prov_b1.call_options[0] is not None
    assert prov_b1.call_options[0].max_output_tokens == 2048
    assert prov_b1.call_options[1] is not None
    assert prov_b1.call_options[1].max_output_tokens == 600

    # P1 pir_analysis == 2048, structured intermediates == 1536, primary/final == 600
    prov_p1 = SimulationFakeProvider(
        dispatcher=_pilot_dispatcher(),
        default_text=json.dumps({"remaining_units": 330, "gross_revenue_usd": 1320}),
    )
    paced_p1 = BudgetedPacedProvider(
        prov_p1, GlobalExperimentState(config=cfg.global_budget)
    )
    svc = PromptCompilerService()
    await run_p1_compiled(
        run_idx=3, case=case_arith, paced_provider=paced_p1, cfg=cfg, service=svc
    )
    assert prov_p1.call_options[0] is not None
    assert prov_p1.call_options[0].max_output_tokens == 2048
    max_tokens_seen = [
        o.max_output_tokens for o in prov_p1.call_options if o is not None
    ]
    assert 2048 in max_tokens_seen
    assert 1536 in max_tokens_seen

    # P1 on structured extraction (m5-dev-02) uses 2048 on PIR and 600 on final generation
    case_ext = select_m5_cases(ds, split="dev", case_ids=("m5-dev-02",))[0]
    prov_ext = SimulationFakeProvider(
        dispatcher=_pilot_dispatcher(),
        default_text=json.dumps(
            {
                "vendor_name": "Northwind Freight",
                "invoice_number": "INV-4092",
                "total_eur": 1280,
            }
        ),
    )
    paced_ext = BudgetedPacedProvider(
        prov_ext, GlobalExperimentState(config=cfg.global_budget)
    )
    await run_p1_compiled(
        run_idx=4, case=case_ext, paced_provider=paced_ext, cfg=cfg, service=svc
    )
    ext_tokens = [o.max_output_tokens for o in prov_ext.call_options if o is not None]
    assert ext_tokens == [2048, 600]


async def test_m5_groq_finish_reason_and_truncated_structured_response() -> None:
    # 1. GroqProvider preserves finish_reason="length" from HTTP choice payload
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": '{"primary_objective": '},
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1600,
                    "completion_tokens": 600,
                    "total_tokens": 2200,
                },
            },
        )

    settings = Settings.model_validate(
        {
            "api_key": SecretStr("gsk_secret_trunc_key"),
            "model": "qwen/qwen3.8-27b",
            "response_format": "json_object",
            "retries": 0,
        }
    )
    groq = GroqProvider(settings, transport=httpx.MockTransport(handler))
    comp = await groq.complete(
        "sys",
        "usr",
        {},
        options=GenerationOptions(
            model="qwen/qwen3.8-27b", response_format="json_object"
        ),
    )
    assert comp.finish_reason == "length"
    assert comp.usage is not None
    assert comp.usage.total_tokens == 2200

    # 2. PromptCompilerService handles truncated PIR analysis cleanly as OUTPUT_TRUNCATED
    svc = PromptCompilerService()
    res = await svc.execute(
        ExecuteRequest(
            instruction="Extract invoice fields from note.",
            execution_budget=ExecutionBudget(
                stage_output_limits=StageOutputTokenLimits()
            ),
        ),
        groq,
    )
    assert res.execution_status == RuntimeStatus.OUTPUT_TRUNCATED
    assert res.truncated_stage == "pir_analysis"
    assert res.finish_reason == "length"
    assert res.usage.actual_provider_attempts == 1
    assert res.usage.reported_total_tokens == 2200

    # 3. Runtime stage truncation returns OUTPUT_TRUNCATED without parsing incomplete JSON
    ds = load_m5_dataset()
    case_write = select_m5_cases(ds, split="dev", case_ids=("m5-dev-04",))[0]

    class _TruncatingFeedbackProvider(SimulationFakeProvider):
        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object] | None = None,
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            if (schema or {}).get("title") == "RefinementFeedback":
                self.calls.append((system, user, schema or {}))
                self.call_options.append(options)
                return Completion(
                    content='{"actionable_issues": [',
                    attempts=1,
                    usage=Usage(
                        prompt_tokens=300, completion_tokens=768, total_tokens=1068
                    ),
                    finish_reason="length",
                )
            return await super().complete(system, user, schema, options=options)

    pir_json = {
        "primary_objective": {
            "text": "Explain connection pooling",
            "source": "explicit",
            "strength": "mandatory",
            "rationale": None,
        },
        "secondary_objectives": [],
        "instructions": [
            {
                "text": "Explain connection pooling using at most 45 words and without mentioning Redis or NGINX.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
        "task_category": "creative_video",
        "task_complexity": "complex",
        "input_requirements": [],
        "available_context": [],
        "explicit_constraints": [
            {
                "text": "at most 45 words",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            {
                "text": "without mentioning Redis or NGINX",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
        ],
        "inferred_constraints": [],
        "output_requirements": [],
        "success_criteria": [],
        "ambiguities": [],
        "contradictions": [],
        "assumptions": [],
        "verification_requirements": [],
        "required_external_capabilities": [],
        "execution_budget_preferences": [],
    }
    _ = case_write
    # Build direct Feedback truncation test via compile_strategy + runtime
    from promptcompiler.pir import PIR

    pir_w = PIR.model_validate_json(
        json.dumps(
            {
                **pir_json,
                "schema_version": "1.0",
                "original_instruction": (
                    "Explain connection pooling "
                    "Explain connection pooling using at most 45 words and without mentioning Redis or NGINX. "
                    "at most 45 words without mentioning Redis or NGINX"
                ),
            }
        )
    )
    sp_w = route_strategy(
        pir_w, RoutingConfig(max_model_calls=12, max_refinement_iterations=1)
    )
    cp_w = compile_strategy(
        pir_w,
        sp_w,
        execution_budget=ExecutionBudget(
            max_provider_attempts=12,
            max_refinement_iterations=1,
            stage_output_limits=StageOutputTokenLimits(),
        ),
    )
    from promptcompiler.compiler import execute_compiled_plan

    t_prov = _TruncatingFeedbackProvider(
        dispatcher={
            "MetaPromptArtifact": json.dumps(
                {
                    "task_framing": "Explain concisely.",
                    "ordered_guidance": ["Reuse TCP/TLS sockets"],
                    "preserved_constraints": [
                        "at most 45 words",
                        "without mentioning Redis or NGINX",
                    ],
                    "output_format_instructions": "Prose under 45 words.",
                }
            ),
            "ExecutionPlanArtifact": json.dumps(
                {
                    "variables_and_inputs": ["pool"],
                    "ordered_steps": ["Explain socket reuse"],
                    "constraint_checks": [
                        "at most 45 words",
                        "without mentioning Redis or NGINX",
                    ],
                }
            ),
        },
        default_text="Connection pooling reuses persistent TCP sockets across requests to cut handshake latency.",
    )
    ctx_w = ExecutionContext(t_prov, cp_w.execution_bounds)
    rt_res = await execute_compiled_plan(cp_w, pir_w, ctx_w)
    assert rt_res.status == RuntimeStatus.OUTPUT_TRUNCATED
    assert rt_res.truncated_stage is not None
    assert "refine_feedback" in rt_res.truncated_stage
    assert rt_res.finish_reason == "length"
    assert rt_res.budget.calls_with_usage >= 1


async def test_m5_timeout_and_early_stop_accounting_reconciliation() -> None:
    # Timeout inside inner HTTP counts on BOTH global state and per-run ExecutionContext;
    # early-stop rejection counts as locally_blocked_operations (0 actual HTTP attempts!)
    state = GlobalExperimentState(
        config=GlobalBudgetConfig(
            max_attempts=5,
            min_spacing_seconds=0.0,
            max_consecutive_rate_limits=1,
        )
    )

    class _TimeoutThenRateLimit(FakeProvider):
        def __init__(self) -> None:
            super().__init__(Completion(content="ok"))
            self.step = 0

        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object],
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            self.step += 1
            if self.step == 1:
                await asyncio.sleep(0.08)
                return Completion(content="late")
            raise RateLimitError(
                "HTTP 429",
                status_code=429,
                rate_limit_headers={"x-ratelimit-remaining-tokens": "0"},
            )

    paced = BudgetedPacedProvider(_TimeoutThenRateLimit(), state)
    ctx1 = ExecutionContext(paced, ExecutionBudget(request_timeout_seconds=0.02))
    with pytest.raises(ContextExecutionError):
        await ctx1.call("stage_timeout", (PromptMessage(role="user", content="hi"),))
    assert ctx1.snapshot_budget().actual_provider_attempts == 1
    assert ctx1.snapshot_budget().calls_missing_usage == 1
    assert state.actual_attempts == 1
    assert state.calls_missing_usage == 1

    # Second call triggers 429 -> immediate early stop (max_consecutive_rate_limits=1)
    ctx2 = ExecutionContext(paced, ExecutionBudget(request_timeout_seconds=1.0))
    with pytest.raises(ContextExecutionError):
        await ctx2.call("stage_429", (PromptMessage(role="user", content="hi"),))
    assert state.actual_attempts == 2
    assert state.calls_missing_usage == 2
    assert state.early_stop_reason is not None

    # Third call blocked locally BEFORE HTTP -> 0 actual_attempts added, locally_blocked=1!
    ctx3 = ExecutionContext(paced, ExecutionBudget(request_timeout_seconds=1.0))
    with pytest.raises(ContextExecutionError) as exc_info:
        await ctx3.call("stage_blocked", (PromptMessage(role="user", content="hi"),))
    assert exc_info.value.status.value == "budget_exhausted"
    assert ctx3.snapshot_budget().actual_provider_attempts == 0
    assert ctx3.snapshot_budget().locally_blocked_operations == 1
    assert state.actual_attempts == 2
    assert state.calls_missing_usage == 2
    assert state.locally_blocked_operations == 1


def test_m5_clarification_denominator_and_recovery_diagnostic_dry_run() -> None:
    ds = load_m5_dataset()
    c_ext = select_m5_cases(ds, split="dev", case_ids=("m5-dev-02",))[0]
    c_amb = select_m5_cases(ds, split="held_out", case_ids=("m5-eval-09",))[0]
    usage_one = BudgetConsumption(
        reserved_requests=1,
        actual_provider_attempts=1,
        logical_calls=1,
        estimated_input_tokens=1600,
        reported_prompt_tokens=1600,
        reported_completion_tokens=600,
        reported_total_tokens=2200,
        calls_with_usage=1,
        calls_missing_usage=0,
    )
    # Failed B1 PIR analysis (VALIDATION_FAILED / OUTPUT_TRUNCATED) must NOT count toward clarification accuracy!
    b1_val_fail = M5RunRecord(
        run_index=1,
        case_id=c_ext.id,
        task_type=c_ext.task_type,
        mode="B1",
        model="qwen/qwen3.8-27b",
        simulated=True,
        started_utc="t0",
        finished_utc="t1",
        latency_seconds=1.0,
        execution_status="VALIDATION_FAILED",
        failure_reason="Schema error",
        usage=usage_one,
    )
    b1_trunc_fail = b1_val_fail.model_copy(
        update={"execution_status": "OUTPUT_TRUNCATED", "finish_reason": "length"}
    )
    ev1 = evaluate_m5_run(c_ext, b1_val_fail)
    ev2 = evaluate_m5_run(c_ext, b1_trunc_fail)
    assert ev1.clarification_evaluated is False
    assert ev1.clarification_accurate is None
    assert ev2.clarification_evaluated is False
    assert ev2.clarification_accurate is None
    s_b1 = summarize_mode_results("B1", (ev1, ev2))
    assert s_b1.clarification_evaluated_runs == 0
    assert s_b1.clarification_accuracy is None

    # Valid non-generation CLARIFICATION_REQUIRED MUST be evaluated cleanly!
    p1_clarif = M5RunRecord(
        run_index=2,
        case_id=c_amb.id,
        task_type=c_amb.task_type,
        mode="P1",
        model="qwen/qwen3.8-27b",
        simulated=True,
        started_utc="t0",
        finished_utc="t1",
        latency_seconds=1.0,
        execution_status="CLARIFICATION_REQUIRED",
        questions=("Which SQL dialect?",),
        missing_inputs_detected=1,
        usage=usage_one,
    )
    ev3 = evaluate_m5_run(c_amb, p1_clarif)
    assert ev3.clarification_evaluated is True
    assert ev3.clarification_accurate is True
    s_p1 = summarize_mode_results("P1", (ev3,))
    assert s_p1.clarification_evaluated_runs == 1
    assert s_p1.clarification_accuracy == 1.0

    # Recovery diagnostic config passes dry-run check cleanly
    assert (
        main(
            [
                "--config",
                "experiments/configs/m5_recovery_diagnostic_v1.json",
                "--dry-run",
            ]
        )
        == 0
    )
