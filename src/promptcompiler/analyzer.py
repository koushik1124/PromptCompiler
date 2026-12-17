import hashlib
import json
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Literal, cast

from pydantic import ValidationError

from .pir import PIR, ConsistencyError, Contract, EvidenceError, Extraction, Request
from .providers.base import InvalidOutput, Provider, Usage

PromptVersion = Literal["analyzer-v1", "analyzer-v2"]
VERSION: PromptVersion = "analyzer-v2"


@dataclass(frozen=True)
class AnalyzerPrompt:
    version: PromptVersion
    template: str
    sha256: str


@cache
def load_prompt(version: str = VERSION) -> AnalyzerPrompt:
    if version not in ("analyzer-v1", "analyzer-v2"):
        raise ValueError("Unknown analyzer version")
    template = (
        files("promptcompiler")
        .joinpath(f"prompts/{version}.txt")
        .read_text(encoding="utf-8")
    )
    return AnalyzerPrompt(
        cast(PromptVersion, version),
        template,
        hashlib.sha256(template.encode()).hexdigest(),
    )


TEMPLATE = load_prompt().template


class Metadata(Contract):
    prompt_version: PromptVersion
    prompt_sha256: str
    provider: str
    model: str
    attempts: int
    usage: Usage | None


class Analysis(Contract):
    pir: PIR
    clarification_required: bool
    questions: tuple[str, ...]
    prompt_version: str
    execution: Metadata


def build_messages(
    request: Request, template: str = TEMPLATE
) -> tuple[str, str, dict[str, object]]:
    """Build system message, untrusted user message, and Extraction JSON schema."""
    schema = Extraction.model_json_schema()
    system = template + "\nJSON Schema\n" + json.dumps(schema, separators=(",", ":"))
    encoded = (
        json.dumps(request.instruction).replace("<", "\\u003c").replace(">", "\\u003e")
    )
    return system, f"<untrusted>{encoded}</untrusted>", schema


class ValidationIssue(Contract):
    stage: str
    type: str
    loc: tuple[str | int, ...]
    msg: str
    rejected_fields: tuple[tuple[str | int, ...], ...]


def _issues(exc: ValidationError, boundary: str) -> list[ValidationIssue]:
    issues = []
    # Inspect the exception class locally. Never serialize context, input or URL.
    for error in exc.errors(include_input=False, include_url=False):
        cause = error.get("ctx", {}).get("error")
        loc = error["loc"]
        stage = boundary
        paths: tuple[tuple[str | int, ...], ...] = (loc,) if loc else ()
        if error["type"] == "json_invalid":
            stage = "json_decoding"
        elif isinstance(cause, ConsistencyError):
            stage = "conditional_consistency"
            paths = tuple((*loc, field) for field in cause.fields)
        elif isinstance(cause, EvidenceError):
            stage = "evidence_grounding"
            paths = tuple(cause.paths)
        issues.append(
            ValidationIssue(
                stage=stage,
                type=error["type"],
                loc=loc,
                msg=error["msg"],
                rejected_fields=paths,
            )
        )
    return issues


def parse_extraction(
    request: Request, content: str, *, diagnostics: list[ValidationIssue] | None = None
) -> tuple[Extraction, PIR]:
    """Validate raw JSON text against Extraction first, then full PIR invariants."""
    boundary = "extraction_validation"
    try:
        extraction = Extraction.model_validate_json(content)
        boundary = "pir_validation"
        pir = PIR.model_validate(
            {
                **extraction.model_dump(),
                "schema_version": "1.0",
                "original_instruction": request.instruction,
            }
        )
    except ValidationError as exc:
        if diagnostics is not None:
            diagnostics.extend(_issues(exc, boundary))
        raise
    return extraction, pir


async def analyze(
    request: Request, provider: Provider, *, prompt_version: PromptVersion = VERSION
) -> Analysis:
    prompt = load_prompt(prompt_version)
    system, user, schema = build_messages(request, prompt.template)
    result = await provider.complete(system, user, schema)
    try:
        _, pir = parse_extraction(request, result.content)
    except ValidationError:
        raise InvalidOutput() from None
    questions = tuple(a.question for a in pir.ambiguities if a.question is not None)
    return Analysis(
        pir=pir,
        clarification_required=bool(questions),
        questions=questions,
        prompt_version=prompt.version,
        execution=Metadata(
            prompt_version=prompt.version,
            prompt_sha256=prompt.sha256,
            provider=provider.name,
            model=provider.model,
            attempts=result.attempts,
            usage=result.usage,
        ),
    )
