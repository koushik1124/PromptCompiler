"""Milestone 3 Advanced Prompting Engine."""

from collections.abc import Awaitable, Callable

from ..routing.registry import TechniqueId
from .context import ExecutionContext
from .contracts import (
    BudgetConsumption,
    ExampleEntry,
    ExecutionBudget,
    ExecutionEvent,
    ExecutionStatus,
    IntermediateArtifact,
    PromptMessage,
    StageRecord,
    TechniqueConfig,
    TechniqueInput,
    TechniqueResult,
    ValidationResult,
)
from .techniques import (
    run_chain_of_verification,
    run_contrastive_prompting,
    run_direct_prompting,
    run_dynamic_few_shot,
    run_least_to_most,
    run_meta_prompting,
    run_plan_and_solve,
    run_self_consistency,
    run_self_refine,
)

TechniqueExecutor = Callable[
    [TechniqueInput, ExecutionContext], Awaitable[TechniqueResult]
]

TECHNIQUE_EXECUTORS: dict[TechniqueId, TechniqueExecutor] = {
    TechniqueId.DIRECT_PROMPTING: run_direct_prompting,
    TechniqueId.META_PROMPTING: run_meta_prompting,
    TechniqueId.DYNAMIC_FEW_SHOT: run_dynamic_few_shot,
    TechniqueId.CONTRASTIVE_PROMPTING: run_contrastive_prompting,
    TechniqueId.LEAST_TO_MOST: run_least_to_most,
    TechniqueId.PLAN_AND_SOLVE: run_plan_and_solve,
    TechniqueId.SELF_CONSISTENCY: run_self_consistency,
    TechniqueId.CHAIN_OF_VERIFICATION: run_chain_of_verification,
    TechniqueId.SELF_REFINE: run_self_refine,
}


async def execute_technique(
    technique_id: TechniqueId,
    tech_input: TechniqueInput,
    ctx: ExecutionContext,
) -> TechniqueResult:
    """Execute a single registered prompting technique inside a bounded ExecutionContext."""
    executor = TECHNIQUE_EXECUTORS[technique_id]
    return await executor(tech_input, ctx)


__all__ = [
    "TECHNIQUE_EXECUTORS",
    "BudgetConsumption",
    "ExampleEntry",
    "ExecutionBudget",
    "ExecutionContext",
    "ExecutionEvent",
    "ExecutionStatus",
    "IntermediateArtifact",
    "PromptMessage",
    "StageRecord",
    "TechniqueConfig",
    "TechniqueInput",
    "TechniqueResult",
    "ValidationResult",
    "execute_technique",
]
