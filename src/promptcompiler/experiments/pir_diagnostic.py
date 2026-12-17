"""Single-case, local-only PIR diagnostic. No routing or generation."""

import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field, SecretStr, ValidationError
from pydantic_core import from_json

from ..analyzer import (
    VERSION,
    ValidationIssue,
    build_messages,
    load_prompt,
    parse_extraction,
)
from ..config import Settings, load_env_mapping
from ..engine.context import ContextExecutionError, ExecutionContext
from ..engine.contracts import ExecutionBudget, PromptMessage
from ..pir import PIR, Contract, Request
from ..providers.base import GenerationOptions, Provider, is_length_truncation
from ..providers.groq import GroqProvider
from ..verification import VerificationDiagnostic
from .m5_dataset import M5BenchmarkCase, load_m5_dataset, select_m5_cases

CONFIG = Path("experiments/configs/m5_pir_diagnostic_v1.json")
OUTPUT = Path(".pir-diagnostics")


class DiagnosticConfig(Contract):
    case_id: Literal["m5-dev-02"]
    model: Literal["qwen/qwen3.8-27b"]
    temperature: float = Field(ge=0, le=0)
    response_format: Literal["json_object"]
    max_output_tokens: Literal[2048]
    retries: Literal[0]
    max_provider_attempts: Literal[1]
    local_capture: Literal[True]


def load_case() -> tuple[DiagnosticConfig, M5BenchmarkCase]:
    cfg = DiagnosticConfig.model_validate_json(CONFIG.read_bytes())
    (case,) = select_m5_cases(load_m5_dataset(), split="dev", case_ids=(cfg.case_id,))
    return cfg, case


# Suppress sensitive content as a unit, including derived representations.
_PRIVATE = re.compile(
    r"authorization|bearer\s+|gsk_|sk-[\w-]{12,}|api[_-]?key|<think(?:ing)?>|"
    r'"\s*(?:reasoning(?:_content)?|hidden_reasoning|chain_of_thought|analysis|provider_metadata|headers)\s*"\s*:',
    re.IGNORECASE,
)


def _safe_issue(issue: ValidationIssue) -> dict[str, object]:
    fields = issue.model_dump()
    for name in ("loc", "rejected_fields", "msg"):
        if _PRIVATE.search(json.dumps(fields[name], ensure_ascii=False)):
            fields[name] = "[REDACTED]" if name == "msg" else []
    return fields


def _save(record: dict[str, object], directory: Path) -> Path:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / f"pir-{uuid4().hex}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    return path


def diagnostic_messages(
    request: Request, version: str
) -> tuple[str, str, dict[str, object], dict[str, str]]:
    prompt = load_prompt(version)
    system, user, schema = build_messages(request, prompt.template)
    return (
        system,
        user,
        schema,
        {
            "prompt_version": version,
            "prompt_sha256": prompt.sha256,
            "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
        },
    )


async def capture(
    cfg: DiagnosticConfig,
    case: M5BenchmarkCase,
    provider: Provider,
    directory: Path,
    *,
    prompt_version: str = VERSION,
) -> Path:
    request = Request(instruction=case.original_instruction)
    system, user, schema, metadata = diagnostic_messages(request, prompt_version)
    options = GenerationOptions(
        model=cfg.model,
        temperature=cfg.temperature,
        response_format=cfg.response_format,
        max_output_tokens=cfg.max_output_tokens,
        retries=cfg.retries,
        timeout_seconds=30.0,
    )
    ctx = ExecutionContext(
        provider,
        ExecutionBudget(
            max_provider_attempts=cfg.max_provider_attempts,
            max_output_tokens_per_call=cfg.max_output_tokens,
        ),
    )
    completion, _ = await ctx.call(
        "pir_analysis",
        (
            PromptMessage(role="system", content=system),
            PromptMessage(role="user", content=user),
        ),
        schema,
        options=options,
    )
    content = completion.content
    issues: list[ValidationIssue] = []
    failed: str | None = None
    last = "provider_response"
    validated = None
    if is_length_truncation(completion.finish_reason):
        failed = "output_truncated"
    else:
        try:
            _, pir = parse_extraction(request, content, diagnostics=issues)
        except ValidationError:
            failed = issues[0].stage
            if failed in ("pir_validation", "evidence_grounding"):
                last = "extraction_validation"
            elif failed != "json_decoding":
                last = "json_decoding"
        else:
            validated = pir.model_dump(mode="json")
            last = "pir_validation"

    # Decoding here is for inspection only. It never replaces model_validate_json.
    try:
        parsed = from_json(content, allow_inf_nan=False)
        json.dumps(parsed, allow_nan=False)
    except (ValueError, OverflowError, RecursionError):
        parsed = None

    record: dict[str, object] = {
        **cfg.model_dump(),
        **metadata,
        "provider": provider.name,
        "original_instruction": request.instruction,
        "supplied_context": case.supplied_context,
        "actual_provider_attempts": completion.attempts,
        "finish_reason": completion.finish_reason,
        "usage": completion.usage.model_dump() if completion.usage else None,
        "last_successful_stage": last,
        "first_failed_stage": failed,
        "error_count": len(issues),
        "errors": [_safe_issue(issue) for issue in issues],
        "raw_completion": content,
        "parsed_json": parsed,
        "validated_pir": validated,
    }
    for key in ("original_instruction", "supplied_context", "finish_reason"):
        if _PRIVATE.search(json.dumps(record[key], ensure_ascii=False)):
            record[key] = "[REDACTED]"
    if (
        record["original_instruction"] == "[REDACTED]"
        or _PRIVATE.search(content)
        or _PRIVATE.search(json.dumps(parsed, ensure_ascii=False))
    ):
        record.update(raw_completion="[REDACTED]", parsed_json=None, validated_pir=None)
    return _save(record, directory)


def redact_diagnostic_text(text: str) -> str:
    """Redact private reasoning, provider metadata, or credential-like content."""
    if _PRIVATE.search(text):
        return "[REDACTED]"
    return text


def capture_rejected_pir(
    *,
    experiment_id: str,
    case_id: str,
    model: str,
    prompt_version: str,
    prompt_sha256: str,
    execution_status: str,
    last_successful_stage: str | None,
    failure_reason: str | None,
    pir: PIR,
    verification_diagnostics: tuple[VerificationDiagnostic, ...],
    directory: Path = OUTPUT,
) -> Path:
    """Persist an opt-in sanitized local capture of a failed P1 run's PIR and verification contract."""
    pir_payload = pir.model_dump(mode="json")
    diag_payload = [d.model_dump(mode="json") for d in verification_diagnostics]
    safe_reason = (
        redact_diagnostic_text(failure_reason) if failure_reason is not None else None
    )
    if _PRIVATE.search(json.dumps(pir_payload, ensure_ascii=False)):
        rejected_pir: dict[str, object] | None = None
    else:
        rejected_pir = pir_payload
    if _PRIVATE.search(json.dumps(diag_payload, ensure_ascii=False)):
        diag_payload = []

    record: dict[str, object] = {
        "capture_kind": "rejected_p1_pir",
        "experiment_id": experiment_id,
        "case_id": case_id,
        "model": model,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha256,
        "execution_status": execution_status,
        "last_successful_stage": last_successful_stage,
        "failure_reason": safe_reason,
        "verification_diagnostics": diag_payload,
        "rejected_pir": rejected_pir,
    }
    return _save(record, directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument(
        "--prompt-version", choices=("analyzer-v1", "analyzer-v2"), default=VERSION
    )
    args = parser.parse_args()
    cfg, case = load_case()
    if args.dry_run:
        _, _, _, metadata = diagnostic_messages(
            Request(instruction=case.original_instruction), args.prompt_version
        )
        print(
            json.dumps(
                {
                    "stage": "pir_analysis",
                    **metadata,
                    **cfg.model_dump(),
                    "actual_provider_attempts": 0,
                    "artifact_written": False,
                }
            )
        )
        return
    key = load_env_mapping().get("GROQ_API_KEY", "")
    if not key:
        parser.error("GROQ_API_KEY is required for --live")
    settings = Settings(
        api_key=SecretStr(key),
        model=cfg.model,
        retries=cfg.retries,
        response_format=cfg.response_format,
        temperature=cfg.temperature,
        max_output_tokens=cfg.max_output_tokens,
    )
    try:
        path = asyncio.run(
            capture(
                cfg,
                case,
                GroqProvider(settings),
                OUTPUT,
                prompt_version=args.prompt_version,
            )
        )
    except ContextExecutionError:
        raise SystemExit(
            "No analyzer completion received. No retry attempted."
        ) from None
    data = json.loads(path.read_bytes())
    print(f"Local diagnostic saved to {path}")
    if data["first_failed_stage"]:
        raise SystemExit(
            f"Stopped at {data['first_failed_stage']} ({data['error_count']} validation errors)."
        )
    print("PIR validated. Historical failure was not reproduced.")


if __name__ == "__main__":
    main()
