from enum import StrEnum
from typing import Any, Literal

from pydantic import Field

from ..pir import PIR, Contract
from ..providers.base import Usage
from ..routing.registry import TechniqueId


class ExecutionStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    UNMET_PREREQUISITE = "unmet_prerequisite"
    BUDGET_EXHAUSTED = "budget_exhausted"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    CANCELLED = "cancelled"
    VALIDATION_FAILED = "validation_failed"
    PROVIDER_FAILED = "provider_failed"


class PromptMessage(Contract):
    role: Literal["system", "user"]
    content: str = Field(min_length=1)


class ExampleEntry(Contract):
    id: str = Field(pattern=r"^[a-zA-Z0-9._-]+$")
    task_category: str = Field(min_length=1)
    output_format: str = Field(min_length=1)
    input_text: str = Field(min_length=1)
    output_text: str = Field(min_length=1)
    provenance: str = Field(min_length=1)


class TechniqueConfig(Contract):
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_output_tokens: int | None = Field(default=None, ge=1, le=32768)
    top_k_examples: int = Field(default=2, ge=1, le=10)
    example_token_budget: int = Field(default=1000, ge=50, le=16000)
    include_curated_library: bool = True
    max_subproblems: int = Field(default=4, ge=1, le=10)
    max_verification_questions: int = Field(default=4, ge=1, le=10)
    factored_verification: bool = True
    candidate_count: int = Field(default=3, ge=1, le=10)
    max_refinement_iterations: int = Field(default=2, ge=0, le=5)
    available_capabilities: tuple[str, ...] = ()
    fallback_to_direct_on_meta_invalid: bool = False
    allow_creative_self_consistency: bool = False


class ExecutionBudget(Contract):
    max_provider_attempts: int = Field(default=12, ge=1, le=100)
    max_candidate_generations: int = Field(default=5, ge=1, le=20)
    max_refinement_iterations: int = Field(default=3, ge=0, le=10)
    max_subproblems: int = Field(default=5, ge=1, le=12)
    max_verification_questions: int = Field(default=5, ge=1, le=12)
    max_output_tokens_per_call: int | None = Field(default=None, ge=1, le=32768)
    max_estimated_input_tokens: int = Field(default=40000, ge=100, le=1000000)
    max_cumulative_tokens: int | None = Field(default=None, ge=100, le=1000000)
    request_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    deadline_seconds: float | None = Field(default=120.0, gt=0.0, le=3600.0)


class TechniqueInput(Contract):
    pir: PIR
    context: tuple[str, ...] = ()
    supplied_examples: tuple[ExampleEntry, ...] = ()
    config: TechniqueConfig = TechniqueConfig()


class BudgetConsumption(Contract):
    reserved_requests: int
    actual_provider_attempts: int
    logical_calls: int
    estimated_input_tokens: int
    reported_prompt_tokens: int | None
    reported_completion_tokens: int | None
    reported_total_tokens: int | None
    calls_with_usage: int
    calls_missing_usage: int
    token_bound_type: Literal["post_call_cumulative_and_estimated_input"] = (
        "post_call_cumulative_and_estimated_input"
    )


class ExecutionEvent(Contract):
    timestamp_utc: str
    event_type: str
    stage_id: str
    detail: str
    attempt: int | None = None
    usage: Usage | None = None


class StageRecord(Contract):
    stage_id: str
    name: str
    messages: tuple[PromptMessage, ...]
    schema_used: dict[str, Any] | None = None
    raw_output: str | None = None
    parsed_output: dict[str, Any] | list[Any] | str | None = None
    attempts: int = 0
    usage: Usage | None = None
    estimated_input_tokens: int = 0
    status: ExecutionStatus
    error: str | None = None


class ValidationResult(Contract):
    passed: bool
    checks: tuple[str, ...] = ()
    failures: tuple[str, ...] = ()


class IntermediateArtifact(Contract):
    artifact_type: str
    stage_id: str
    data: dict[str, Any]


class TechniqueResult(Contract):
    technique_id: TechniqueId
    template_id: str
    template_version: str
    status: ExecutionStatus
    final_output: str | None = None
    structured_output: dict[str, Any] | None = None
    stages: tuple[StageRecord, ...] = ()
    artifacts: tuple[IntermediateArtifact, ...] = ()
    validation: ValidationResult = ValidationResult(passed=True)
    budget: BudgetConsumption
    events: tuple[ExecutionEvent, ...] = ()
    failure_reason: str | None = None
    termination_reason: str | None = None
    provider_name: str
    model_name: str
    simulated: bool = False
