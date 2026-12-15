import json
from importlib.resources import files

from pydantic import ValidationError

from .pir import PIR, Contract, Extraction, Request
from .providers.base import InvalidOutput, Provider, Usage

VERSION = "analyzer-v1"
TEMPLATE = (
    files("promptcompiler")
    .joinpath(f"prompts/{VERSION}.txt")
    .read_text(encoding="utf-8")
)


class Metadata(Contract):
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


def parse_extraction(request: Request, content: str) -> tuple[Extraction, PIR]:
    """Validate raw JSON text against Extraction first, then full PIR invariants."""
    extraction = Extraction.model_validate_json(content)
    pir = PIR.model_validate(
        {
            **extraction.model_dump(),
            "schema_version": "1.0",
            "original_instruction": request.instruction,
        }
    )
    return extraction, pir


async def analyze(request: Request, provider: Provider) -> Analysis:
    system, user, schema = build_messages(request, TEMPLATE)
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
        prompt_version=VERSION,
        execution=Metadata(
            provider=provider.name,
            model=provider.model,
            attempts=result.attempts,
            usage=result.usage,
        ),
    )
