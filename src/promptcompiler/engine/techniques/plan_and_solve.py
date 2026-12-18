from pydantic import Field

from ...pir import Contract
from ...routing.registry import TechniqueId
from ..context import ExecutionContext
from ..contracts import (
    ExecutionStatus,
    IntermediateArtifact,
    PromptMessage,
    StageRecord,
    TechniqueInput,
    TechniqueResult,
    ValidationResult,
)
from ..templates import load_technique_template
from .base import (
    build_constraint_envelope,
    build_supplied_context,
    check_text_preserves_constraints,
    collect_mandatory_items,
    contains_override_injection,
    execute_structured_stage,
    execute_text_stage,
    final_answer_options,
    finalize_result,
    wrap_untrusted,
)


class ExecutionPlanArtifact(Contract):
    variables_and_inputs: tuple[str, ...] = ()
    ordered_steps: tuple[str, ...] = Field(min_length=1)
    constraint_checks: tuple[str, ...] = ()


async def run_plan_and_solve(
    tech_input: TechniqueInput, ctx: ExecutionContext
) -> TechniqueResult:
    """Adapted two-stage Plan-and-Solve: generate & validate structured plan, then execute."""
    template = load_technique_template(TechniqueId.PLAN_AND_SOLVE)
    pir = tech_input.pir
    envelope = build_constraint_envelope(pir)
    supplied_ctx = build_supplied_context(tech_input)
    mandatory_items = collect_mandatory_items(pir)

    stages: list[StageRecord] = []
    artifacts: list[IntermediateArtifact] = []

    # Stage 1: Create structured execution plan
    plan_messages = (
        PromptMessage(
            role="system",
            content=f"{template.stages['create_plan']}\n\n{envelope}",
        ),
        PromptMessage(
            role="user",
            content=wrap_untrusted(
                "plan_and_solve_source",
                {
                    "instruction": pir.original_instruction,
                    "supplied_context": supplied_ctx,
                    "mandatory_constraints": list(mandatory_items),
                },
            ),
        ),
    )
    plan_stage, plan_artifact = await execute_structured_stage(
        ctx=ctx,
        stage_id="ps_create_plan",
        name="Create Structured Execution Plan",
        messages=plan_messages,
        model_cls=ExecutionPlanArtifact,
        temperature=tech_input.config.temperature,
    )
    stages.append(plan_stage)

    if plan_artifact is None:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=plan_stage.status,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False, failures=(plan_stage.error or "Plan generation failed",)
            ),
            failure_reason=plan_stage.error,
        )

    artifacts.append(
        IntermediateArtifact(
            artifact_type="execution_plan",
            stage_id="ps_create_plan",
            data=plan_artifact.model_dump(mode="json"),
        )
    )

    # Validate plan against PIR constraints & boundary safety
    combined_plan = " ".join(
        [
            *plan_artifact.variables_and_inputs,
            *plan_artifact.ordered_steps,
            *plan_artifact.constraint_checks,
        ]
    )
    val_failures: list[str] = []
    if contains_override_injection(combined_plan):
        val_failures.append("Generated plan contained policy-override text")
    missing = check_text_preserves_constraints(combined_plan, mandatory_items)
    if missing:
        val_failures.append(f"Plan omitted mandatory PIR constraints: {missing}")

    if val_failures:
        artifacts.append(
            IntermediateArtifact(
                artifact_type="plan_validation",
                stage_id="ps_validate_plan",
                data={"passed": False, "failures": val_failures},
            )
        )
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=ExecutionStatus.VALIDATION_FAILED,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False,
                checks=("plan_checked_against_pir_constraints",),
                failures=tuple(val_failures),
            ),
            failure_reason="; ".join(val_failures),
        )

    artifacts.append(
        IntermediateArtifact(
            artifact_type="plan_validation",
            stage_id="ps_validate_plan",
            data={"passed": True, "failures": []},
        )
    )

    # Stage 2: Execute validated plan
    exec_messages = (
        PromptMessage(
            role="system",
            content=f"{template.stages['execute_plan']}\n\n{envelope}",
        ),
        PromptMessage(
            role="user",
            content="\n\n".join(
                [
                    wrap_untrusted(
                        "validated_execution_plan",
                        plan_artifact.model_dump(mode="json"),
                    ),
                    wrap_untrusted(
                        "task_input",
                        {
                            "instruction": pir.original_instruction,
                            "supplied_context": supplied_ctx,
                        },
                    ),
                ]
            ),
        ),
    )
    exec_stage, final_out = await execute_text_stage(
        ctx=ctx,
        options=final_answer_options(pir),
        stage_id="ps_execute_plan",
        name="Execute Validated Plan",
        messages=exec_messages,
        temperature=tech_input.config.temperature,
    )
    stages.append(exec_stage)

    return finalize_result(
        tech_input=tech_input,
        template=template,
        ctx=ctx,
        status=exec_stage.status,
        stages=stages,
        artifacts=artifacts,
        validation=ValidationResult(
            passed=final_out is not None,
            checks=("plan_checked_against_pir_constraints",),
        ),
        final_output=final_out,
        failure_reason=exec_stage.error,
    )
