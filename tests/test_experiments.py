import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from promptcompiler import analyzer
from promptcompiler.experiments.dataset import (
    REQUIRED_PHENOMENA,
    BenchmarkCase,
    BenchmarkDataset,
    find_held_out_leakage,
    load_dataset,
)
from promptcompiler.experiments.evaluator import (
    ExecutionRecord,
    evaluate_execution,
    re_evaluate_raw_results,
    summarize_variant,
    validate_raw_content,
)
from promptcompiler.experiments.runner import (
    BudgetConfigurationError,
    ExperimentConfig,
    ExperimentPlan,
    ExperimentResult,
    LiveApprovalRequiredError,
    MissingCredentialsError,
    run_experiment,
)
from promptcompiler.experiments.runner import main as runner_main
from promptcompiler.experiments.variants import (
    PromptVariant,
    VariantMetadata,
    load_variants,
)
from promptcompiler.pir import Extraction, Request
from promptcompiler.providers.base import (
    AuthenticationError,
    Completion,
    FakeProvider,
    Provider,
    ProviderError,
    ProviderTimeout,
    RateLimitError,
    Unavailable,
    Usage,
)


def _req(text: str, reason: str | None = None, **kwargs: object) -> dict[str, object]:
    return dict(
        text=text,
        source="inferred" if reason else "explicit",
        rationale=reason,
        strength="mandatory",
        **kwargs,
    )


def _valid_extraction_json(
    goal: str | None = "Explain HTTPS",
    category: str = "writing",
    **kwargs: object,
) -> str:
    data: dict[str, Any] = {field: [] for field in Extraction.model_fields}
    data.update(
        primary_objective=_req(goal) if goal else None,
        task_category=category,
        task_complexity="simple",
    )
    data.update(kwargs)
    return json.dumps(data)


class SequenceProvider:
    name = "fake"
    model = "fixture-seq"

    def __init__(self, responses: list[Completion | ProviderError]) -> None:
        self._responses = iter(responses)
        self.calls: list[tuple[str, str, dict[str, object]]] = []

    async def complete(
        self, system: str, user: str, schema: dict[str, object]
    ) -> Completion:
        self.calls.append((system, user, schema))
        item = next(self._responses)
        if isinstance(item, ProviderError):
            raise item
        return item


def test_prompt_variant_isolation() -> None:
    variants = load_variants()
    expected_ids = {
        "P0",
        "P1",
        "P2",
        "P3",
        "P4",
        "P4_no_few_shot",
        "P4_no_contrastive",
        "P4_no_evidence",
        "P4_no_clarification",
    }
    assert set(variants.keys()) == expected_ids
    assert analyzer.VERSION == "analyzer-v2"
    assert variants["P4"].template == analyzer.load_prompt("analyzer-v1").template
    assert variants["P4"].template != analyzer.TEMPLATE
    # P0..P4 templates must all be distinct
    progressive_templates = [variants[f"P{i}"].template for i in range(5)]
    assert len(set(progressive_templates)) == 5
    # Ablations must all differ from P4
    for ablation_id in (
        "P4_no_few_shot",
        "P4_no_contrastive",
        "P4_no_evidence",
        "P4_no_clarification",
    ):
        assert variants[ablation_id].template != variants["P4"].template


def test_dataset_validation_and_phenomena_coverage() -> None:
    dataset = load_dataset()
    dev_cases = dataset.select(split="dev")
    held_out_cases = dataset.select(split="held_out")
    assert len(dev_cases) >= 6
    assert len(held_out_cases) >= 24
    covered_held_out = {tag for case in held_out_cases for tag in case.phenomena}
    assert REQUIRED_PHENOMENA.issubset(covered_held_out)


def test_held_out_separation() -> None:
    dataset = load_dataset()
    variants = load_variants()
    assert find_held_out_leakage(dataset, variants) == []

    held_out = dataset.select(split="held_out")[0]
    leaky = PromptVariant(
        metadata=VariantMetadata(
            id="leaky",
            group="progressive",
            file="leaky.txt",
            description="Synthetic leak test",
            techniques=(),
            removed_from_p4=(),
            overlap_notes="test",
        ),
        template=f"Prompt includes {held_out.instruction}",
        sha256="abc",
    )
    assert find_held_out_leakage(dataset, {"leaky": leaky}) == [("leaky", held_out.id)]


def test_raw_vs_pir_validation_stages() -> None:
    req = Request(instruction="Write a short note")
    assert validate_raw_content(req, "{bad")[3] == "json_invalid"
    assert validate_raw_content(req, "{}")[3] == "extraction_schema_invalid"
    # Valid Extraction schema, but fails PIR.evidence() verbatim check
    non_verbatim = _valid_extraction_json(goal="Invented non-verbatim goal")
    raw_ok, ext_ok, pir_ok, stage, _, _ = validate_raw_content(req, non_verbatim)
    assert raw_ok and ext_ok and not pir_ok
    assert stage == "pir_validation_invalid"

    valid_json = _valid_extraction_json(goal="Write a short note")
    raw_ok, ext_ok, pir_ok, stage, _, pir = validate_raw_content(req, valid_json)
    assert raw_ok and ext_ok and pir_ok and stage == "valid" and pir is not None


def test_evaluation_calculations_and_human_review() -> None:
    dataset = load_dataset()
    # eval-07 has mandatory iOS 17 + two preferences (playful, short paragraphs)
    case = dataset.select(case_ids=("eval-07",))[0]
    content = _valid_extraction_json(
        goal="Draft a release announcement for our v3.2 mobile app update",
        category="writing",
        explicit_constraints=[
            _req("minimum OS is iOS 17"),
            {**_req("ideally keep the tone playful"), "strength": "preference"},
            # Misclassify second preference as mandatory to verify detection
            _req("prefer short paragraphs"),
        ],
        assumptions=["20% faster"],  # triggers prohibited assumption hit
    )
    record = ExecutionRecord(
        experiment_id="test",
        variant_id="P4",
        case_id=case.id,
        repetition=1,
        provider="fake",
        model="fixture",
        response_format="json_object",
        temperature=0.0,
        provider_succeeded=True,
        raw_json_valid=True,
        extraction_schema_valid=True,
        final_pir_valid=True,
        validation_stage="valid",
        attempts=1,
        retries=0,
        latency_ms=12.5,
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        raw_content=content,
        parsed_pir={
            **json.loads(content),
            "schema_version": "1.0",
            "original_instruction": case.instruction,
        },
    )
    ev, review = evaluate_execution(record, case)
    assert ev.final_pir_valid
    assert ev.task_category_correct is True
    assert ev.mandatory_tp == 1 and ev.mandatory_fp == 0 and ev.mandatory_fn == 0
    assert ev.preference_matched == 1
    assert ev.preference_misclassified_mandatory == 1
    assert ev.preference_accuracy == 0.5
    assert ev.unsupported_inference_triggered is True
    assert ev.prohibited_hits == ("20% faster",)
    assert ev.needs_human_review and review is not None
    assert review.reviewer_decision == "pending"


def test_summarize_variant_includes_failures_in_denominator() -> None:
    dataset = load_dataset()
    case = dataset.select(case_ids=("eval-01",))[0]
    ok_content = _valid_extraction_json(
        goal="Explain how HTTPS certificates prevent eavesdropping", category="writing"
    )
    ok_record = ExecutionRecord(
        experiment_id="test",
        variant_id="P0",
        case_id=case.id,
        repetition=1,
        provider="fake",
        model="fixture",
        response_format="json_object",
        temperature=0.0,
        provider_succeeded=True,
        raw_json_valid=True,
        extraction_schema_valid=True,
        final_pir_valid=True,
        validation_stage="valid",
        attempts=1,
        retries=0,
        latency_ms=10.0,
        usage=Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        raw_content=ok_content,
        parsed_pir={
            **json.loads(ok_content),
            "schema_version": "1.0",
            "original_instruction": case.instruction,
        },
    )
    fail_record = ExecutionRecord(
        experiment_id="test",
        variant_id="P0",
        case_id=case.id,
        repetition=2,
        provider="fake",
        model="fixture",
        response_format="json_object",
        temperature=0.0,
        provider_succeeded=False,
        raw_json_valid=False,
        extraction_schema_valid=False,
        final_pir_valid=False,
        validation_stage="provider_timeout",
        attempts=2,
        retries=1,
        latency_ms=30000.0,
        error_type="ProviderTimeout",
    )
    ev_ok, _ = evaluate_execution(ok_record, case)
    ev_fail, _ = evaluate_execution(fail_record, case)
    summary = summarize_variant("P0", [ev_ok, ev_fail])
    assert summary.total_runs == 2
    assert summary.provider_success_count == 1
    assert summary.provider_failure_count == 1
    assert summary.provider_success_rate == 0.5
    assert summary.final_pir_valid_rate == 0.5
    assert summary.failure_breakdown == {"provider_timeout": 1}


async def test_dry_run_and_planned_counts(tmp_path: Path) -> None:
    pilot_cfg = ExperimentConfig.model_validate_json(
        Path("experiments/configs/pilot_v1.json").read_text(encoding="utf-8")
    )
    assert pilot_cfg.split == "dev"
    assert pilot_cfg.case_ids == (
        "dev-01",
        "dev-02",
        "dev-03",
        "dev-04",
        "dev-05",
        "dev-06",
    )
    assert pilot_cfg.model == "qwen/qwen3.8-27b"
    assert pilot_cfg.retries == 0
    plan = await run_experiment(pilot_cfg, execute_live=False, results_root=tmp_path)
    assert isinstance(plan, ExperimentPlan)
    assert plan.dry_run is True
    assert plan.planned_requests == 30
    assert plan.max_possible_http_requests == 30
    assert plan.within_call_budget is True
    assert plan.within_retry_inclusive_budget is True
    assert list(tmp_path.iterdir()) == []

    full_cfg = ExperimentConfig.model_validate_json(
        Path("experiments/configs/full_ablation_v1.json").read_text(encoding="utf-8")
    )
    full_plan = await run_experiment(
        full_cfg, execute_live=False, results_root=tmp_path
    )
    assert isinstance(full_plan, ExperimentPlan)
    assert full_plan.planned_requests == 216
    assert full_plan.max_possible_http_requests == 432


async def test_prevention_of_automatic_live_requests(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="no-auto",
        variants=("P0",),
        case_ids=("eval-01",),
        max_calls=1,
    )
    fake = FakeProvider(Completion("{}"))
    with pytest.raises(LiveApprovalRequiredError):
        await run_experiment(
            cfg,
            execute_live=True,
            approve_live=False,
            provider=fake,
            results_root=tmp_path,
        )
    assert not fake.calls


def test_cli_blocks_live_without_approval(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    monkeypatch.setenv("GROQ_MODEL", "dummy-model")
    code = runner_main(
        [
            "--config",
            "experiments/configs/pilot_v1.json",
            "--execute-live",
        ]
    )
    assert code == 2
    assert "explicit approval" in capsys.readouterr().err


async def test_missing_credentials_handling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    cfg = ExperimentConfig(
        experiment_id="missing-creds",
        variants=("P0",),
        case_ids=("eval-01",),
        max_calls=1,
    )
    with pytest.raises(MissingCredentialsError) as exc_info:
        await run_experiment(
            cfg, execute_live=True, approve_live=True, results_root=tmp_path
        )
    assert "GROQ_API_KEY" in str(exc_info.value)
    assert "GROQ_MODEL" in str(exc_info.value)


async def test_budget_enforcement_calls_and_tokens(tmp_path: Path) -> None:
    too_many = ExperimentConfig(
        experiment_id="over-calls",
        variants=("P0", "P1"),
        case_ids=("eval-01", "eval-05"),
        max_calls=2,
    )
    with pytest.raises(BudgetConfigurationError):
        await run_experiment(
            too_many,
            execute_live=True,
            approve_live=True,
            provider=FakeProvider(Completion("{}")),
            results_root=tmp_path,
        )

    token_limited = ExperimentConfig(
        experiment_id="token-stop",
        variants=("P0", "P1", "P2"),
        case_ids=("eval-01",),
        max_calls=3,
        max_tokens=15,
    )
    provider = SequenceProvider(
        [
            Completion(
                _valid_extraction_json(
                    goal="Explain how HTTPS certificates prevent eavesdropping"
                ),
                Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            ),
            Completion(
                "{}", Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20)
            ),
        ]
    )
    res = await run_experiment(
        token_limited,
        execute_live=True,
        approve_live=True,
        provider=provider,
        results_root=tmp_path,
    )
    assert isinstance(res, ExperimentResult)
    assert res.executed_requests == 1
    assert res.actual_provider_requests == 1
    assert res.stopped_early_reason is not None
    assert "max_tokens=15" in res.stopped_early_reason


async def test_retry_inclusive_request_budget_cap(tmp_path: Path) -> None:
    from promptcompiler.config import Settings
    from promptcompiler.providers.groq import GroqProvider

    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        # First call returns 500 to force a retry (2 HTTP requests), then 200
        if http_calls == 1:
            return httpx.Response(500)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": _valid_extraction_json(
                                goal="Explain how HTTPS certificates prevent eavesdropping"
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 5,
                    "total_tokens": 10,
                },
            },
        )

    groq = GroqProvider(
        Settings.model_validate(
            {"api_key": "test-key", "model": "qwen/qwen3.8-27b", "retries": 1}
        ),
        transport=httpx.MockTransport(handler),
    )
    cfg = ExperimentConfig(
        experiment_id="retry-cap",
        variants=("P0", "P1", "P2"),
        case_ids=("eval-01",),
        retries=1,
        max_calls=3,
        delay_seconds=0.0,
        rate_limit_cooldown_seconds=0.0,
    )
    res = await run_experiment(
        cfg,
        execute_live=True,
        approve_live=True,
        provider=groq,
        results_root=tmp_path,
    )
    assert isinstance(res, ExperimentResult)
    # First logical call consumed 2 HTTP calls (retry), second consumed 1 -> total 3 == max_calls!
    assert http_calls == 3
    assert res.actual_provider_requests == 3
    assert res.executed_requests == 2
    assert res.stopped_early_reason is not None
    assert "max_calls=3" in res.stopped_early_reason


async def test_provider_failure_recording_and_serialization(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="failures",
        variants=("P0", "P1"),
        case_ids=("eval-01",),
        retries=0,
        max_calls=2,
        rate_limit_cooldown_seconds=0.0,
    )
    provider = SequenceProvider(
        [
            ProviderTimeout("timeout"),
            Unavailable("rate limit"),
        ]
    )
    res = await run_experiment(
        cfg,
        execute_live=True,
        approve_live=True,
        provider=provider,
        results_root=tmp_path,
    )
    assert isinstance(res, ExperimentResult)
    assert res.executed_requests == 2
    assert res.summaries["P0"].provider_failure_count == 1
    assert res.summaries["P0"].final_pir_valid_rate == 0.0
    assert res.summaries["P1"].failure_breakdown == {"provider_unavailable": 1}

    run_dir = Path(res.run_dir)
    assert (run_dir / "config_snapshot.json").exists()
    assert (run_dir / "raw_results.jsonl").exists()
    assert (run_dir / "evaluations.jsonl").exists()
    assert (run_dir / "human_review.json").exists()
    assert (run_dir / "summary.json").exists()

    raw_lines = (run_dir / "raw_results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 2
    parsed_summary = ExperimentResult.model_validate_json(
        (run_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert parsed_summary.executed_requests == 2


async def test_no_secret_leakage_in_persisted_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret = "gsk_super_secret_test_value_12345"
    monkeypatch.setenv("GROQ_API_KEY", secret)
    monkeypatch.setenv("GROQ_MODEL", "llama-test")

    from promptcompiler.config import Settings
    from promptcompiler.providers.groq import GroqProvider

    def transport_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"bad key {secret}")

    groq = GroqProvider(
        Settings.model_validate(
            {"api_key": secret, "model": "llama-test", "retries": 0}
        ),
        transport=httpx.MockTransport(transport_handler),
    )
    cfg = ExperimentConfig(
        experiment_id="secret-check",
        variants=("P0",),
        case_ids=("eval-01",),
        model="llama-test",
        retries=0,
        max_calls=1,
    )
    res = await run_experiment(
        cfg,
        execute_live=True,
        approve_live=True,
        provider=groq,
        results_root=tmp_path,
    )
    assert isinstance(res, ExperimentResult)
    run_dir = Path(res.run_dir)
    for file_path in run_dir.iterdir():
        assert secret not in file_path.read_text(encoding="utf-8")


def test_held_out_leakage_blocked_by_runner(tmp_path: Path) -> None:
    dataset = load_dataset()
    held_out_case = dataset.select(split="held_out")[0]
    leaky_variants = {
        "P0": PromptVariant(
            metadata=VariantMetadata(
                id="P0",
                group="progressive",
                file="P0.txt",
                description="leaky",
                techniques=(),
                removed_from_p4=(),
                overlap_notes="leaky",
            ),
            template=f"Analyze: {held_out_case.instruction}",
            sha256="123",
        )
    }
    cfg = ExperimentConfig(
        experiment_id="leak-block",
        variants=("P0",),
        case_ids=(held_out_case.id,),
    )
    with pytest.raises(ValueError, match="Held-out leakage"):
        import asyncio

        asyncio.run(
            run_experiment(
                cfg,
                execute_live=False,
                results_root=tmp_path,
                variants=leaky_variants,
                dataset=dataset,
            )
        )


def test_benchmark_case_model_validation() -> None:
    with pytest.raises(ValueError, match="conflicting_requirements"):
        BenchmarkCase.model_validate_json(
            json.dumps(
                {
                    "id": "bad-01",
                    "split": "dev",
                    "phenomena": ["contradictory_requirements"],
                    "instruction": "Do A and not A",
                    "expected_task_category": "other",
                    "expected_mandatory_constraints": [],
                    "expected_preferences": [],
                    "expected_ambiguity_categories": [],
                    "expected_blocking_clarification": True,
                    "expected_contradictions": [
                        {"first_keywords": ["a"], "second_keywords": ["not"]}
                    ],
                    "prohibited_unsupported_assumptions": [],
                    "rationale": "Invalid because conflicting_requirements is missing",
                }
            )
        )
    assert BenchmarkDataset is not None
    assert isinstance(Provider, object)


def test_explicit_vs_inferred_and_derived_verification_evaluation() -> None:
    dataset = load_dataset()
    case = dataset.select(case_ids=("dev-02",))[0]
    content = _valid_extraction_json(
        goal="Summarize the quarterly report",
        category="writing",
        input_requirements=[_req("quarterly report", availability="missing")],
        explicit_constraints=[
            _req("under 200 words"),
            {**_req("preferably using bullet points"), "strength": "preference"},
        ],
        output_requirements=[
            _req("Summary of the quarterly report", "Objective requires summary")
        ],
        verification_requirements=[
            _req("Count words to verify under 200", "Verify word limit")
        ],
        success_criteria=[_req("Summary is under 200 words", "Explicit limit")],
        ambiguities=[
            {
                "category": "missing_context",
                "detail": "Missing report",
                "blocking": True,
                "question": "Please provide the report.",
            }
        ],
    )
    record = ExecutionRecord(
        experiment_id="eval-sep",
        variant_id="P4",
        case_id=case.id,
        repetition=1,
        provider="fake",
        model="fixture",
        response_format="json_object",
        temperature=0.0,
        provider_succeeded=True,
        raw_json_valid=True,
        extraction_schema_valid=True,
        final_pir_valid=True,
        validation_stage="valid",
        attempts=1,
        retries=0,
        latency_ms=10.0,
        usage=Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        raw_content=content,
        parsed_pir={
            **json.loads(content),
            "schema_version": "1.0",
            "original_instruction": case.instruction,
        },
    )
    ev, review = evaluate_execution(record, case)
    # Inferred output/verification requirements must NOT inflate FP for explicit mandatory constraints
    assert ev.mandatory_tp == 1 and ev.mandatory_fp == 0
    assert ev.mandatory_precision == 1.0 and ev.mandatory_recall == 1.0
    assert ev.preference_accuracy == 1.0
    assert ev.inferred_requirements_count == 1
    assert ev.derived_output_requirements_count == 1
    assert ev.derived_verification_requirements_count == 1
    # Inferred/derived items still require independent human review
    assert ev.needs_human_review and review is not None
    assert len(review.derived_output_requirements) == 1
    assert len(review.derived_verification_requirements) == 1
    assert len(review.inferred_requirements) == 1

    # No positive contradiction case completed -> contradiction_positive_recall must be None (N/A)
    summary = summarize_variant("P4", [ev])
    assert summary.contradiction_positive_count == 0
    assert summary.contradiction_positive_recall is None
    assert summary.contradiction_negative_count == 1
    assert summary.contradiction_true_negative_rate == 1.0
    assert summary.total_derived_verification_requirements == 1


async def test_early_stop_on_repeated_and_permanent_provider_failures(
    tmp_path: Path,
) -> None:
    cfg = ExperimentConfig(
        experiment_id="early-stop-consecutive",
        variants=("P0", "P1", "P2", "P3"),
        split="dev",
        case_ids=("dev-01",),
        retries=0,
        max_calls=4,
        max_consecutive_provider_failures=2,
        rate_limit_cooldown_seconds=0.0,
    )
    provider = SequenceProvider(
        [
            RateLimitError("429", status_code=429, retry_after_seconds=0.0),
            RateLimitError("429", status_code=429, retry_after_seconds=0.0),
            RateLimitError("429", status_code=429, retry_after_seconds=0.0),
        ]
    )
    res = await run_experiment(
        cfg,
        execute_live=True,
        approve_live=True,
        provider=provider,
        results_root=tmp_path,
    )
    assert isinstance(res, ExperimentResult)
    assert res.executed_requests == 2
    assert res.stopped_early_reason is not None
    assert "2 consecutive provider failures" in res.stopped_early_reason

    # Permanent auth error stops immediately on call 1
    auth_cfg = ExperimentConfig(
        experiment_id="early-stop-auth",
        variants=("P0", "P1"),
        split="dev",
        case_ids=("dev-01",),
        retries=0,
        max_calls=2,
        stop_on_auth_or_model_error=True,
    )
    auth_provider = SequenceProvider(
        [
            AuthenticationError(
                "bad key", status_code=401, provider_error_code="invalid_api_key"
            )
        ]
    )
    auth_res = await run_experiment(
        auth_cfg,
        execute_live=True,
        approve_live=True,
        provider=auth_provider,
        results_root=tmp_path,
    )
    assert isinstance(auth_res, ExperimentResult)
    assert auth_res.executed_requests == 1
    assert auth_res.stopped_early_reason is not None
    assert "authentication" in auth_res.stopped_early_reason


async def test_diagnostic_plan_and_historical_pilot_preservation(
    tmp_path: Path,
) -> None:
    diag_cfg = ExperimentConfig.model_validate_json(
        Path("experiments/configs/diagnostic_v1.json").read_text(encoding="utf-8")
    )
    diag_plan = await run_experiment(
        diag_cfg, execute_live=False, results_root=tmp_path
    )
    assert isinstance(diag_plan, ExperimentPlan)
    assert diag_plan.planned_requests <= 3
    assert diag_plan.max_possible_http_requests <= 3
    assert diag_plan.dry_run is True

    # Historical pilot artifacts exist and offline re-evaluation preserves them
    pilot_raw = Path("experiments/results/pilot-v1_20261215T110838Z/raw_results.jsonl")
    assert pilot_raw.exists()
    before_bytes = pilot_raw.read_bytes()
    out_dir = tmp_path / "re_eval"
    summaries, reviews = re_evaluate_raw_results(pilot_raw, load_dataset(), out_dir)
    assert pilot_raw.read_bytes() == before_bytes
    assert summaries["P4"].mandatory_precision == 1.0
    assert summaries["P4"].contradiction_positive_recall is None
    assert summaries["P4"].contradiction_true_negative_rate == 1.0
    assert len(reviews) == 1
