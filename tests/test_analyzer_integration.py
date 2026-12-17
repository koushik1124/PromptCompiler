"""Offline replay of the captured v2 response and versioned experiment selection."""

import hashlib
import json
from pathlib import Path

import pytest

from promptcompiler.analyzer import PromptVersion, analyze, load_prompt
from promptcompiler.compiler.service import ExecuteRequest, PromptCompilerService
from promptcompiler.experiments.m5_runner import (
    BudgetedPacedProvider,
    GlobalExperimentState,
    M5ExperimentConfig,
    M5RunnerError,
    run_b1_structured_direct,
    run_m5_experiment,
    run_p1_compiled,
)
from promptcompiler.experiments.pir_diagnostic import load_case
from promptcompiler.pir import PIR, Request
from promptcompiler.providers.base import (
    Completion,
    FakeProvider,
    GenerationOptions,
    Usage,
)

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = json.loads((ROOT / "tests/fixtures/pir_evidence_v2.json").read_bytes())
RECOVERY = M5ExperimentConfig.model_validate_json(
    (ROOT / "experiments/configs/m5_recovery_diagnostic_v1.json").read_bytes()
)


async def test_v2_default_replays_exact_captured_pir() -> None:
    _, case = load_case()
    captured = PIR.model_validate_json(json.dumps(CAPTURE["validated_pir"]))
    assert captured.original_instruction == case.original_instruction
    assert CAPTURE["error_count"] == 0 and CAPTURE["actual_provider_attempts"] == 1
    assert CAPTURE["finish_reason"] == "stop"
    usage = Usage.model_validate(CAPTURE["usage"])
    assert usage == Usage(prompt_tokens=1878, completion_tokens=1667, total_tokens=3545)
    provider = FakeProvider(
        Completion(CAPTURE["raw_completion"], usage, finish_reason="stop")
    )
    analysis = await analyze(Request(instruction=case.original_instruction), provider)
    assert analysis.pir == captured
    assert (
        analysis.execution.prompt_version == CAPTURE["prompt_version"] == "analyzer-v2"
    )
    assert analysis.execution.prompt_sha256 == CAPTURE["prompt_sha256"]
    assert (
        hashlib.sha256(provider.calls[0][0].encode()).hexdigest()
        == CAPTURE["system_sha256"]
    )


@pytest.mark.parametrize("version", ["analyzer-v1", "analyzer-v2"])
async def test_execution_prompt_on_rejection(version: PromptVersion) -> None:
    provider = FakeProvider(Completion("{"))
    req = ExecuteRequest(instruction="Write a poem", prompt_version=version)
    result = await PromptCompilerService().execute(req, provider)
    assert result.execution_status == "VALIDATION_FAILED"
    assert result.prompt_version == version
    assert result.prompt_sha256 == load_prompt(version).sha256
    assert provider.calls[0][0].startswith(load_prompt(version).template)


@pytest.mark.parametrize("version", ["analyzer-v1", "analyzer-v2"])
async def test_m5_analyzer_metadata_and_resume(
    tmp_path: Path, version: PromptVersion
) -> None:
    _, case = load_case()
    cfg = RECOVERY.model_copy(update={"prompt_version": version})
    prompt = load_prompt(version)
    for mode in ("B1", "P1"):
        provider = FakeProvider(Completion("{"))
        paced = BudgetedPacedProvider(
            provider, GlobalExperimentState(cfg.global_budget)
        )
        if mode == "B1":
            record = await run_b1_structured_direct(
                run_idx=1, case=case, cfg=cfg, paced_provider=paced
            )
        else:
            record = await run_p1_compiled(
                run_idx=1,
                case=case,
                cfg=cfg,
                paced_provider=paced,
                service=PromptCompilerService(),
            )
        assert (
            record.prompt_version == version and record.prompt_sha256 == prompt.sha256
        )
        assert provider.calls[0][0].startswith(prompt.template)
    (tmp_path / "raw_results.jsonl").write_text(
        record.model_dump_json() + "\n", encoding="utf-8"
    )
    different = cfg.model_copy(
        update={
            "prompt_version": "analyzer-v2"
            if version == "analyzer-v1"
            else "analyzer-v1"
        }
    )
    with pytest.raises(M5RunnerError, match="Analyzer mismatch"):
        await run_m5_experiment(
            different, provider=FakeProvider(Completion("{}")), resume_dir=tmp_path
        )


class RecoveryProvider(FakeProvider):
    """Use the captured completion once. No live generation usage is implied."""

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
                finish_reason="stop",
            )
        return await super().complete(system, user, schema, options=options)


async def test_recovery_replay_uses_original_budget() -> None:
    _, case = load_case()
    assert RECOVERY.per_run_max_calls_p1 == RECOVERY.global_budget.max_attempts == 5
    provider = RecoveryProvider(
        Completion(
            CAPTURE["raw_completion"],
            Usage.model_validate(CAPTURE["usage"]),
            finish_reason="stop",
        )
    )

    async def simulated_wait(seconds: float) -> None:
        assert 0 < seconds <= 30

    paced = BudgetedPacedProvider(
        provider, GlobalExperimentState(RECOVERY.global_budget, sleep_fn=simulated_wait)
    )
    record = await run_p1_compiled(
        run_idx=1,
        case=case,
        cfg=RECOVERY,
        paced_provider=paced,
        service=PromptCompilerService(),
    )
    assert record.prompt_sha256 == CAPTURE["prompt_sha256"]
    assert (
        record.pir_finish_reason == "stop"
        and record.usage.reported_total_tokens == 3545
    )
    assert record.execution_status == "COMPLETED"
    assert len(provider.calls) == record.usage.actual_provider_attempts == 2
    assert record.usage.calls_missing_usage == 1
    assert (
        record.compiled_stages and record.final_output and record.failure_reason is None
    )
    assert record.selected_techniques == ("direct_prompting", "contrastive_prompting")
    assert [o.max_output_tokens for o in provider.call_options if o] == [2048, 600]
