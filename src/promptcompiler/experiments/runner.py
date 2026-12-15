import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..analyzer import build_messages
from ..config import Settings, load_env_mapping
from ..pir import Request
from ..providers.base import (
    AuthenticationError,
    InvalidOutput,
    InvalidRequestError,
    ModelUnavailableError,
    Provider,
    ProviderError,
    ProviderServerError,
    ProviderTimeout,
    RateLimitError,
    TransportError,
    Unavailable,
    UnknownProviderError,
)
from ..providers.groq import GroqProvider
from .dataset import (
    BenchmarkCase,
    BenchmarkDataset,
    find_held_out_leakage,
    load_dataset,
)
from .evaluator import (
    CaseEvaluation,
    ExecutionRecord,
    HumanReviewRecord,
    ValidationStage,
    VariantSummary,
    evaluate_execution,
    summarize_variant,
    validate_raw_content,
)
from .variants import PromptVariant, load_variants

DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parents[3] / "experiments" / "results"

NON_DETERMINISM_NOTE = (
    "Model generation is not assumed deterministic even when temperature=0.0; "
    "provider serving infrastructure, batching, and hardware floating-point order "
    "can still produce variation across runs."
)


class ExperimentRunnerError(Exception):
    pass


class LiveApprovalRequiredError(ExperimentRunnerError):
    pass


class MissingCredentialsError(ExperimentRunnerError):
    pass


class BudgetConfigurationError(ExperimentRunnerError):
    pass


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    config_version: Literal["1.0"] = "1.0"
    experiment_id: str = Field(pattern=r"^[a-zA-Z0-9._-]+$")
    description: str = ""
    variants: tuple[str, ...] = Field(min_length=1)
    split: Literal["dev", "held_out", "all"] = "held_out"
    case_ids: tuple[str, ...] | None = None
    model: str | None = None
    response_format: Literal["json_schema", "json_object", "text"] = "json_object"
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    retries: int = Field(default=1, ge=0, le=3)
    repetitions: int = Field(default=1, ge=1, le=20)
    max_calls: int = Field(default=50, ge=1)
    max_tokens: int = Field(default=100000, ge=1)
    delay_seconds: float = Field(default=0.0, ge=0.0, le=60.0)
    rate_limit_cooldown_seconds: float = Field(default=2.0, ge=0.0, le=60.0)
    max_retry_delay_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    max_consecutive_provider_failures: int = Field(default=5, ge=1)
    stop_on_auth_or_model_error: bool = True


class ExperimentPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str
    variants: tuple[str, ...]
    case_ids: tuple[str, ...]
    repetitions: int
    planned_requests: int
    max_possible_http_requests: int
    max_calls: int
    max_tokens: int
    within_call_budget: bool
    within_retry_inclusive_budget: bool
    model: str | None
    response_format: str
    temperature: float | None
    timeout_seconds: float
    retries: int
    credentials_configured: bool
    held_out_leaks: tuple[tuple[str, str], ...]
    dry_run: bool = True


class ExperimentResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str
    run_dir: str
    planned_requests: int
    executed_requests: int
    actual_provider_requests: int
    tokens_used: int
    stopped_early_reason: str | None
    summaries: dict[str, VariantSummary]
    human_review_count: int


def credential_instructions() -> str:
    return (
        "Groq credentials are missing or invalid. Configure environment variables "
        "in PowerShell before running live requests:\n"
        "  $env:GROQ_MODEL = Read-Host 'Groq model ID'\n"
        "  $env:GROQ_API_KEY = [System.Net.NetworkCredential]::new('', "
        "(Read-Host 'Groq key' -AsSecureString)).Password"
    )


def build_plan(
    config: ExperimentConfig,
    *,
    variants: dict[str, PromptVariant] | None = None,
    dataset: BenchmarkDataset | None = None,
) -> tuple[
    ExperimentPlan,
    tuple[PromptVariant, ...],
    tuple[BenchmarkCase, ...],
    BenchmarkDataset,
]:
    loaded_variants = variants if variants is not None else load_variants()
    loaded_dataset = dataset if dataset is not None else load_dataset()

    unknown_variants = [v for v in config.variants if v not in loaded_variants]
    if unknown_variants:
        raise ValueError(f"Unknown prompt variants: {unknown_variants}")

    selected_variants = tuple(loaded_variants[v] for v in config.variants)
    selected_cases = loaded_dataset.select(split=config.split, case_ids=config.case_ids)
    if not selected_cases:
        raise ValueError("No benchmark cases matched selection")

    planned_requests = len(selected_variants) * len(selected_cases) * config.repetitions
    max_possible_http_requests = planned_requests * (1 + config.retries)
    leaks = tuple(find_held_out_leakage(loaded_dataset, loaded_variants))

    env = load_env_mapping()
    resolved_model = config.model or env.get("GROQ_MODEL") or None
    has_key = bool(env.get("GROQ_API_KEY", "").strip())

    plan = ExperimentPlan(
        experiment_id=config.experiment_id,
        variants=tuple(v.id for v in selected_variants),
        case_ids=tuple(c.id for c in selected_cases),
        repetitions=config.repetitions,
        planned_requests=planned_requests,
        max_possible_http_requests=max_possible_http_requests,
        max_calls=config.max_calls,
        max_tokens=config.max_tokens,
        within_call_budget=planned_requests <= config.max_calls,
        within_retry_inclusive_budget=max_possible_http_requests <= config.max_calls,
        model=resolved_model,
        response_format=config.response_format,
        temperature=config.temperature,
        timeout_seconds=config.timeout_seconds,
        retries=config.retries,
        credentials_configured=bool(has_key and resolved_model),
        held_out_leaks=leaks,
    )
    return plan, selected_variants, selected_cases, loaded_dataset


def resolve_live_provider(config: ExperimentConfig) -> GroqProvider:
    env = load_env_mapping()
    model = (
        config.model if config.model is not None else env.get("GROQ_MODEL", "")
    ).strip()
    api_key = env.get("GROQ_API_KEY", "").strip()
    if not api_key or not model:
        raise MissingCredentialsError(credential_instructions())
    try:
        settings = Settings.model_validate(
            {
                "api_key": api_key,
                "model": model,
                "timeout": config.timeout_seconds,
                "retries": config.retries,
                "response_format": config.response_format,
                "temperature": config.temperature,
                "max_retry_delay_seconds": config.max_retry_delay_seconds,
            }
        )
    except ValidationError as exc:
        raise MissingCredentialsError(
            f"Invalid Groq settings: {exc}\n{credential_instructions()}"
        ) from None
    return GroqProvider(settings)


def _sanitize_error(message: str, secret: str | None) -> str:
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _append_jsonl(path: Path, payload: BaseModel) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(payload.model_dump_json() + "\n")


async def run_experiment(
    config: ExperimentConfig,
    *,
    execute_live: bool = False,
    approve_live: bool = False,
    provider: Provider | None = None,
    results_root: Path | None = None,
    variants: dict[str, PromptVariant] | None = None,
    dataset: BenchmarkDataset | None = None,
) -> ExperimentPlan | ExperimentResult:
    """Plan or execute a bounded experiment with incremental local persistence."""
    plan, selected_variants, selected_cases, loaded_dataset = build_plan(
        config, variants=variants, dataset=dataset
    )

    if plan.held_out_leaks:
        raise ValueError(
            f"Held-out leakage detected in prompt templates: {plan.held_out_leaks}"
        )

    if not execute_live:
        return plan

    if not approve_live:
        raise LiveApprovalRequiredError(
            "Live execution refused: explicit approval (--approve-live / approve_live=True) is required."
        )

    if not plan.within_call_budget:
        raise BudgetConfigurationError(
            f"Planned requests ({plan.planned_requests}) exceed max_calls ({config.max_calls}). "
            "Reduce selection or raise --max-calls explicitly."
        )

    active_provider: Provider = (
        provider if provider is not None else resolve_live_provider(config)
    )
    secret_value = (
        active_provider.settings.api_key.get_secret_value()
        if isinstance(active_provider, GroqProvider)
        else None
    )

    root = results_root if results_root is not None else DEFAULT_RESULTS_ROOT
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / f"{config.experiment_id}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    snapshot = {
        "config": config.model_dump(mode="json"),
        "dataset_version": loaded_dataset.dataset_version,
        "dataset_sha256": loaded_dataset.sha256(),
        "variants": {
            v.id: {"file": v.metadata.file, "sha256": v.sha256}
            for v in selected_variants
        },
        "provider": active_provider.name,
        "model": active_provider.model,
        "actual_settings": {
            "response_format": config.response_format,
            "temperature": config.temperature,
            "timeout_seconds": config.timeout_seconds,
            "retries": config.retries,
            "repetitions": config.repetitions,
            "max_calls": config.max_calls,
            "max_tokens": config.max_tokens,
        },
        "determinism_disclaimer": NON_DETERMINISM_NOTE,
        "started_at_utc": timestamp,
    }
    (run_dir / "config_snapshot.json").write_text(
        json.dumps(snapshot, indent=2), encoding="utf-8"
    )

    raw_path = run_dir / "raw_results.jsonl"
    eval_path = run_dir / "evaluations.jsonl"
    review_path = run_dir / "human_review.json"
    summary_path = run_dir / "summary.json"

    evaluations_by_variant: dict[str, list[CaseEvaluation]] = {
        v.id: [] for v in selected_variants
    }
    review_records: list[HumanReviewRecord] = []
    calls_made = 0
    actual_provider_requests = 0
    tokens_used = 0
    consecutive_provider_failures = 0
    stopped_early_reason: str | None = None

    stage_map: tuple[tuple[type[ProviderError], ValidationStage], ...] = (
        (RateLimitError, "provider_rate_limit"),
        (ProviderServerError, "provider_server_error"),
        (TransportError, "provider_transport_error"),
        (AuthenticationError, "provider_authentication_error"),
        (ModelUnavailableError, "provider_model_unavailable"),
        (InvalidRequestError, "provider_invalid_request"),
        (UnknownProviderError, "provider_unknown_error"),
        (ProviderTimeout, "provider_timeout"),
        (InvalidOutput, "provider_invalid_envelope"),
        (Unavailable, "provider_unavailable"),
        (ProviderError, "provider_error"),
    )

    for rep in range(1, config.repetitions + 1):
        for case in selected_cases:
            for variant in selected_variants:
                remaining_budget = config.max_calls - actual_provider_requests
                if remaining_budget <= 0:
                    stopped_early_reason = (
                        f"Reached max_calls={config.max_calls} "
                        f"(actual_provider_requests={actual_provider_requests})"
                    )
                    break
                if tokens_used >= config.max_tokens:
                    stopped_early_reason = (
                        f"Reached max_tokens={config.max_tokens} (used={tokens_used})"
                    )
                    break

                if calls_made > 0 and config.delay_seconds > 0:
                    await asyncio.sleep(config.delay_seconds)

                request = Request(instruction=case.instruction)
                system, user, schema = build_messages(request, variant.template)

                effective_retries = min(config.retries, remaining_budget - 1)
                call_provider: Provider = active_provider
                if (
                    isinstance(active_provider, GroqProvider)
                    and effective_retries != active_provider.settings.retries
                ):
                    clamped_settings = active_provider.settings.model_copy(
                        update={"retries": effective_retries}
                    )
                    call_provider = GroqProvider(
                        clamped_settings,
                        transport=active_provider.transport,
                        jitter_fn=active_provider._jitter_fn,
                    )

                start = time.perf_counter()
                calls_made += 1
                exec_record: ExecutionRecord
                cooldown_seconds = 0.0

                try:
                    completion = await call_provider.complete(system, user, schema)
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    actual_provider_requests += completion.attempts
                    consecutive_provider_failures = 0
                    (
                        raw_json_valid,
                        ext_valid,
                        pir_valid,
                        stage,
                        val_err,
                        pir,
                    ) = validate_raw_content(request, completion.content)
                    if completion.usage and completion.usage.total_tokens is not None:
                        tokens_used += completion.usage.total_tokens
                    exec_record = ExecutionRecord(
                        experiment_id=config.experiment_id,
                        variant_id=variant.id,
                        case_id=case.id,
                        repetition=rep,
                        provider=active_provider.name,
                        model=active_provider.model,
                        response_format=config.response_format,
                        temperature=config.temperature,
                        provider_succeeded=True,
                        raw_json_valid=raw_json_valid,
                        extraction_schema_valid=ext_valid,
                        final_pir_valid=pir_valid,
                        validation_stage=stage,
                        validation_error=val_err,
                        attempts=completion.attempts,
                        retries=max(0, completion.attempts - 1),
                        latency_ms=round(latency_ms, 2),
                        usage=completion.usage,
                        raw_content=_sanitize_error(completion.content, secret_value),
                        parsed_pir=pir.model_dump(mode="json") if pir else None,
                        rate_limit_headers=completion.rate_limit_headers,
                    )
                except ProviderError as exc:
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    failure_stage: ValidationStage = "provider_error"
                    for err_cls, mapped_stage in stage_map:
                        if isinstance(exc, err_cls):
                            failure_stage = mapped_stage
                            break
                    attempts_used = max(1, exc.attempts)
                    actual_provider_requests += attempts_used
                    if not isinstance(exc, InvalidOutput):
                        consecutive_provider_failures += 1
                    else:
                        consecutive_provider_failures = 0

                    if isinstance(exc, Unavailable):
                        retry_after = exc.retry_after_seconds or 0.0
                        cooldown_seconds = min(
                            config.max_retry_delay_seconds,
                            max(config.rate_limit_cooldown_seconds, retry_after),
                        )

                    exec_record = ExecutionRecord(
                        experiment_id=config.experiment_id,
                        variant_id=variant.id,
                        case_id=case.id,
                        repetition=rep,
                        provider=active_provider.name,
                        model=active_provider.model,
                        response_format=config.response_format,
                        temperature=config.temperature,
                        provider_succeeded=False,
                        raw_json_valid=False,
                        extraction_schema_valid=False,
                        final_pir_valid=False,
                        validation_stage=failure_stage,
                        attempts=attempts_used,
                        retries=max(0, attempts_used - 1),
                        latency_ms=round(latency_ms, 2),
                        error_type=type(exc).__name__,
                        error_message=_sanitize_error(str(exc), secret_value),
                        error_category=exc.category,
                        http_status=exc.status_code,
                        provider_error_code=exc.provider_error_code,
                        retry_after_seconds=exc.retry_after_seconds,
                        rate_limit_headers=exc.rate_limit_headers,
                    )

                    if config.stop_on_auth_or_model_error and isinstance(
                        exc, (AuthenticationError, ModelUnavailableError)
                    ):
                        stopped_early_reason = f"Stopped early on permanent provider error ({exc.category})"
                    elif (
                        consecutive_provider_failures
                        >= config.max_consecutive_provider_failures
                    ):
                        stopped_early_reason = (
                            f"Stopped early after {consecutive_provider_failures} "
                            "consecutive provider failures"
                        )

                _append_jsonl(raw_path, exec_record)
                eval_row, review_row = evaluate_execution(exec_record, case)
                _append_jsonl(eval_path, eval_row)
                evaluations_by_variant[variant.id].append(eval_row)
                if review_row is not None:
                    review_records.append(review_row)
                    review_path.write_text(
                        json.dumps(
                            [r.model_dump(mode="json") for r in review_records],
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                if stopped_early_reason:
                    break
                if cooldown_seconds > 0:
                    await asyncio.sleep(cooldown_seconds)
            if stopped_early_reason:
                break
        if stopped_early_reason:
            break

    summaries: dict[str, VariantSummary] = {
        vid: summarize_variant(vid, rows)
        for vid, rows in evaluations_by_variant.items()
        if rows
    }
    result = ExperimentResult(
        experiment_id=config.experiment_id,
        run_dir=str(run_dir),
        planned_requests=plan.planned_requests,
        executed_requests=calls_made,
        actual_provider_requests=actual_provider_requests,
        tokens_used=tokens_used,
        stopped_early_reason=stopped_early_reason,
        summaries=summaries,
        human_review_count=len(review_records),
    )
    summary_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    if not review_path.exists():
        review_path.write_text("[]\n", encoding="utf-8")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PromptCompiler Milestone 1.1 bounded experiment runner"
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to versioned experiment configuration JSON file",
    )
    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Experiment identifier (defaults to 'manual-run' without --config)",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        help="Prompt variant IDs (e.g. P0 P1 P2 P3 P4)",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        help="Specific benchmark case IDs",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "held_out", "all"],
        help="Dataset split to run",
    )
    parser.add_argument("--model", help="Override Groq model ID")
    parser.add_argument(
        "--response-format",
        choices=["json_schema", "json_object", "text"],
        help="Provider response_format",
    )
    parser.add_argument("--temperature", type=float, help="Sampling temperature")
    parser.add_argument("--repetitions", type=int, help="Repetitions per cell")
    parser.add_argument("--max-calls", type=int, help="Maximum API calls allowed")
    parser.add_argument("--max-tokens", type=int, help="Maximum total token budget")
    parser.add_argument("--timeout", type=float, help="Request timeout in seconds")
    parser.add_argument(
        "--retries", type=int, help="Provider retries on transient errors"
    )
    parser.add_argument(
        "--delay-seconds", type=float, help="Inter-request delay in seconds"
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="Directory where experiment run artifacts are stored",
    )
    parser.add_argument(
        "--execute-live",
        action="store_true",
        help="Attempt live Groq API execution (still requires --approve-live)",
    )
    parser.add_argument(
        "--approve-live",
        action="store_true",
        help="Explicitly approve spending API requests for this run",
    )
    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    base: dict[str, object] = {}
    if args.config is not None:
        base = json.loads(Path(args.config).read_text(encoding="utf-8"))

    overrides: dict[str, object] = {
        "experiment_id": args.experiment_id,
        "variants": tuple(args.variants) if args.variants else None,
        "case_ids": tuple(args.cases) if args.cases else None,
        "split": args.split,
        "model": args.model,
        "response_format": args.response_format,
        "temperature": args.temperature,
        "repetitions": args.repetitions,
        "max_calls": args.max_calls,
        "max_tokens": args.max_tokens,
        "timeout_seconds": args.timeout,
        "retries": args.retries,
        "delay_seconds": args.delay_seconds,
    }
    for key, val in overrides.items():
        if val is not None:
            base[key] = val
    if "experiment_id" not in base:
        base["experiment_id"] = "manual-run"
    if "variants" not in base:
        base["variants"] = ("P0", "P1", "P2", "P3", "P4")
    return ExperimentConfig.model_validate(base)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = build_config_from_args(args)
        outcome = asyncio.run(
            run_experiment(
                config,
                execute_live=bool(args.execute_live),
                approve_live=bool(args.approve_live),
                results_root=args.results_dir,
            )
        )
    except ExperimentRunnerError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, ValueError, ValidationError) as exc:
        print(f"Experiment configuration error: {exc}", file=sys.stderr)
        return 1

    print(outcome.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
