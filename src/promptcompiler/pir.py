from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Text = Annotated[str, Field(pattern=r"\S")]
Instruction = Annotated[str, Field(min_length=1, max_length=12000, pattern=r"\S")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Request(Contract):
    instruction: Instruction


class Category(StrEnum):
    WRITING = "writing"
    VIDEO = "creative_video"
    SOFTWARE = "software_engineering"
    RESEARCH = "research"
    ANALYSIS = "analysis"
    OTHER = "other"
    UNKNOWN = "unknown"


class Complexity(StrEnum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    UNKNOWN = "unknown"


class Gap(StrEnum):
    OBJECTIVE = "missing_objective"
    CONTEXT = "missing_context"
    FORMAT = "undefined_output_format"
    CONSTRAINT = "unclear_constraints"
    CONFLICT = "conflicting_requirements"
    RESOURCE = "missing_external_resources"
    AUDIENCE = "unspecified_target_audience"


class ConsistencyError(ValueError):
    """A conditional rule failed, distinct from structural field errors."""

    def __init__(self, message: str, *fields: str) -> None:
        super().__init__(message)
        self.fields = fields


class EvidenceError(ValueError):
    """Keep the offending quote locations without copying their contents."""

    def __init__(self, message: str, paths: list[tuple[str | int, ...]]) -> None:
        super().__init__(message)
        self.paths = paths


class Requirement(Contract):
    text: Text
    source: Literal["explicit", "inferred"]
    strength: Literal["mandatory", "preference"]
    rationale: Text | None

    @model_validator(mode="after")
    def provenance(self) -> Self:
        if (self.source == "inferred") != (self.rationale is not None):
            raise ConsistencyError(
                "Only inferences require a rationale", "source", "rationale"
            )
        return self


class Input(Requirement):
    availability: Literal["provided", "missing", "unknown"]


class Ambiguity(Contract):
    category: Gap
    detail: Text
    blocking: bool
    question: Text | None

    @model_validator(mode="after")
    def clarification(self) -> Self:
        if self.blocking != (self.question is not None):
            raise ConsistencyError(
                "Supply a question exactly when blocking", "blocking", "question"
            )
        return self


class Conflict(Contract):
    first: Text
    second: Text
    explanation: Text


class Extraction(Contract):
    primary_objective: Requirement | None
    secondary_objectives: tuple[Requirement, ...]
    instructions: tuple[Requirement, ...]
    task_category: Category
    task_complexity: Complexity
    input_requirements: tuple[Input, ...]
    available_context: tuple[Text, ...]
    explicit_constraints: tuple[Requirement, ...]
    inferred_constraints: tuple[Requirement, ...]
    output_requirements: tuple[Requirement, ...]
    success_criteria: tuple[Requirement, ...]
    ambiguities: tuple[Ambiguity, ...]
    contradictions: tuple[Conflict, ...]
    assumptions: tuple[Text, ...]
    verification_requirements: tuple[Requirement, ...]
    required_external_capabilities: tuple[Requirement, ...]
    execution_budget_preferences: tuple[Requirement, ...]

    @model_validator(mode="after")
    def consistency(self) -> Self:
        if any(r.source != "explicit" for r in self.explicit_constraints) or any(
            r.source != "inferred" for r in self.inferred_constraints
        ):
            raise ConsistencyError(
                "Constraint source mismatch",
                "explicit_constraints",
                "inferred_constraints",
            )
        blockers = {a.category for a in self.ambiguities if a.blocking}
        gaps = {a.category for a in self.ambiguities}
        if self.primary_objective is None:
            if Gap.OBJECTIVE not in blockers:
                raise ConsistencyError(
                    "Missing objective must block", "primary_objective", "ambiguities"
                )
        elif Gap.OBJECTIVE in gaps:
            raise ConsistencyError(
                "Objective already supplied", "primary_objective", "ambiguities"
            )
        if self.contradictions:
            if Gap.CONFLICT not in blockers:
                raise ConsistencyError(
                    "Unresolved conflicts must block", "contradictions", "ambiguities"
                )
        elif Gap.CONFLICT in gaps:
            raise ConsistencyError(
                "Conflict evidence missing", "contradictions", "ambiguities"
            )
        for item in self.input_requirements:
            if item.availability == "missing":
                relevant = blockers if item.strength == "mandatory" else gaps
                if not relevant.intersection({Gap.CONTEXT, Gap.RESOURCE}):
                    raise ConsistencyError(
                        "Report missing inputs", "input_requirements", "ambiguities"
                    )
        return self


class PIR(Extraction):
    schema_version: Literal["1.0"]
    original_instruction: Instruction

    @model_validator(mode="after")
    def evidence(self) -> Self:
        quotes: dict[tuple[str | int, ...], str] = {
            ("available_context", i): quote
            for i, quote in enumerate(self.available_context)
        }
        for field in type(self).model_fields:
            value = getattr(self, field)
            for i, entry in enumerate(value if isinstance(value, tuple) else (value,)):
                if isinstance(entry, Requirement) and entry.source == "explicit":
                    path = (
                        (field, i, "text")
                        if isinstance(value, tuple)
                        else (field, "text")
                    )
                    quotes[path] = entry.text
        for i, conflict in enumerate(self.contradictions):
            if conflict.first == conflict.second:
                raise EvidenceError(
                    "Expected distinct conflicting excerpts",
                    [("contradictions", i, "first"), ("contradictions", i, "second")],
                )
            quotes["contradictions", i, "first"] = conflict.first
            quotes["contradictions", i, "second"] = conflict.second
        unsupported = [
            path for path, q in quotes.items() if q not in self.original_instruction
        ]
        if unsupported:
            raise EvidenceError("Unsupported explicit claim", unsupported)
        return self
