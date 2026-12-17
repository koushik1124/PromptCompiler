from enum import StrEnum
from typing import Literal

from pydantic import Field

from ..engine.contracts import ExecutionBudget
from ..pir import Contract
from ..providers.base import GenerationOptions
from ..providers.capabilities import ModelCapabilityProfile
from ..routing.registry import TechniqueId
from ..routing.router import AnalysisUsage

COMPILER_VERSION: Literal["prompt-compiler-v1"] = "prompt-compiler-v1"


class OperationType(StrEnum):
    PROMPT_CONSTRUCTION = "prompt_construction"
    META_PROMPT_GENERATION = "meta_prompt_generation"
    EXAMPLE_SELECTION = "example_selection"
    CONTRASTIVE_PAIR_SELECTION = "contrastive_pair_selection"
    PLAN_GENERATION = "plan_generation"
    DECOMPOSITION = "decomposition"
    SUBPROBLEM_EXECUTION = "subproblem_execution"
    PRIMARY_GENERATION = "primary_generation"
    CANDIDATE_GENERATION = "candidate_generation"
    CANDIDATE_AGGREGATION = "candidate_aggregation"
    VERIFICATION_QUESTION_GENERATION = "verification_question_generation"
    VERIFICATION_ANSWERING = "verification_answering"
    VERIFICATION_REVISION = "verification_revision"
    FEEDBACK_GENERATION = "feedback_generation"
    REFINEMENT = "refinement"
    OUTPUT_VALIDATION = "output_validation"


class CompilationStatus(StrEnum):
    COMPILED = "COMPILED"
    CLARIFICATION_REQUIRED = "CLARIFICATION_REQUIRED"
    INFEASIBLE = "INFEASIBLE"
    REJECTED = "REJECTED"


class DynamicExpansionSpec(Contract):
    is_dynamic: bool = False
    max_expansions: int = Field(default=1, ge=1, le=20)
    expansion_source: str | None = None


class CompiledStage(Contract):
    stage_id: str = Field(pattern=r"^[a-zA-Z0-9._-]+$")
    name: str = Field(min_length=1)
    operation_type: OperationType
    source_techniques: tuple[TechniqueId, ...] = ()
    depends_on: tuple[str, ...] = ()
    input_artifacts: tuple[str, ...] = ()
    output_artifact: str = Field(min_length=1)
    template_id: str | None = None
    template_version: str | None = None
    conditional_rule: str | None = None
    dynamic_expansion: DynamicExpansionSpec = DynamicExpansionSpec()
    estimated_calls_min: int = Field(ge=0)
    estimated_calls_max: int = Field(ge=0)
    estimated_tokens_min: int = Field(ge=0)
    estimated_tokens_max: int = Field(ge=0)
    is_mandatory: bool = True


class OptimizationReport(Contract):
    original_proposed_stages: tuple[str, ...]
    compiled_stages: tuple[str, ...]
    shared_operations: tuple[str, ...]
    eliminated_redundant_operations: tuple[str, ...]
    before_estimated_calls: tuple[int, int]
    after_estimated_calls: tuple[int, int]
    before_estimated_tokens: tuple[int, int]
    after_estimated_tokens: tuple[int, int]
    optimization_rationale: tuple[str, ...]
    semantic_limitations: tuple[str, ...]


class ServerSecurityLimits(Contract):
    max_instruction_chars: int = Field(default=12000, ge=1, le=12000)
    max_context_items: int = Field(default=20, ge=0, le=100)
    max_context_total_chars: int = Field(default=24000, ge=0, le=100000)
    max_supplied_examples: int = Field(default=10, ge=0, le=50)
    max_provider_attempts_ceiling: int = Field(default=25, ge=1, le=100)
    max_execution_stages_ceiling: int = Field(default=12, ge=1, le=20)
    max_deadline_seconds_ceiling: float = Field(default=120.0, gt=0.0, le=600.0)
    max_concurrent_executions: int = Field(default=4, ge=1, le=32)
    allowed_models: tuple[str, ...] = ()


class CompiledPlan(Contract):
    plan_id: str = Field(min_length=8)
    schema_version: Literal["1.0"] = "1.0"
    compiler_version: Literal["prompt-compiler-v1"] = COMPILER_VERSION
    pir_reference: dict[str, str]
    strategy_plan_reference: dict[str, str]
    compilation_status: CompilationStatus
    selected_techniques: tuple[TechniqueId, ...]
    stages: tuple[CompiledStage, ...]
    stage_dependencies: dict[str, tuple[str, ...]]
    model_profile: ModelCapabilityProfile
    generation_options: GenerationOptions
    required_capabilities: tuple[str, ...]
    runtime_capabilities_available: tuple[str, ...]
    mandatory_constraints: tuple[str, ...]
    execution_bounds: ExecutionBudget
    analysis_included_in_budget: bool = True
    observed_analysis: AnalysisUsage | None = None
    estimated_future_tokens: tuple[int, int] | None = None
    estimated_model_calls: tuple[int, int]
    estimated_tokens: tuple[int, int]
    optimization_report: OptimizationReport
    compilation_warnings: tuple[str, ...] = ()
    unsupported_operations: tuple[str, ...] = ()
    infeasibility_reasons: tuple[str, ...] = ()
