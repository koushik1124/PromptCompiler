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
    execute_structured_stage,
    execute_text_stage,
    final_answer_options,
    finalize_result,
    norm_text,
    wrap_untrusted,
)


class FeedbackIssue(Contract):
    issue: str = Field(min_length=1)
    target_criterion: str = Field(min_length=1)
    suggested_fix: str = Field(min_length=1)


class RefinementFeedback(Contract):
    actionable_issues: tuple[FeedbackIssue, ...] = ()
    missing_constraints: tuple[str, ...] = ()
    stop_recommended: bool = False
    rationale: str = Field(min_length=1)


async def run_self_refine(
    tech_input: TechniqueInput, ctx: ExecutionContext
) -> TechniqueResult:
    """Iterative draft -> typed actionable feedback -> refine loop with bounded stopping criteria."""
    template = load_technique_template(TechniqueId.SELF_REFINE)
    pir = tech_input.pir
    envelope = build_constraint_envelope(pir)
    supplied_ctx = build_supplied_context(tech_input)
    max_iters = min(
        tech_input.config.max_refinement_iterations,
        ctx.budget.max_refinement_iterations,
    )

    stages: list[StageRecord] = []
    artifacts: list[IntermediateArtifact] = []

    # Stage 1: Initial draft
    draft_stage, current_draft = await execute_text_stage(
        ctx=ctx,
        options=final_answer_options(pir),
        stage_id="sr_initial_draft",
        name="Generate Initial Draft",
        messages=(
            PromptMessage(
                role="system",
                content=f"{template.stages['initial_draft']}\n\n{envelope}",
            ),
            PromptMessage(
                role="user",
                content=wrap_untrusted(
                    "self_refine_task",
                    {
                        "instruction": pir.original_instruction,
                        "supplied_context": supplied_ctx,
                    },
                ),
            ),
        ),
        temperature=tech_input.config.temperature,
    )
    stages.append(draft_stage)
    if current_draft is None:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=draft_stage.status,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False, failures=(draft_stage.error or "Initial draft failed",)
            ),
            failure_reason=draft_stage.error,
        )

    success_criteria = [r.text for r in pir.success_criteria]
    iteration_logs: list[dict[str, object]] = []
    termination_reason = "max_refinement_iterations_zero"

    for iteration in range(1, max_iters + 1):
        if ctx.remaining_attempt_capacity() < 1:
            termination_reason = "budget_exhausted_before_feedback"
            break

        fb_stage, feedback = await execute_structured_stage(
            ctx=ctx,
            stage_id=f"sr_feedback_{iteration}",
            name=f"Refinement Feedback Iteration {iteration}",
            messages=(
                PromptMessage(
                    role="system",
                    content=f"{template.stages['feedback']}\n\n{envelope}",
                ),
                PromptMessage(
                    role="user",
                    content="\n\n".join(
                        [
                            wrap_untrusted(
                                "task_and_criteria",
                                {
                                    "instruction": pir.original_instruction,
                                    "success_criteria": success_criteria,
                                    "supplied_context": supplied_ctx,
                                },
                            ),
                            wrap_untrusted("current_draft", current_draft),
                        ]
                    ),
                ),
            ),
            model_cls=RefinementFeedback,
            temperature=tech_input.config.temperature,
        )
        stages.append(fb_stage)
        if feedback is None:
            termination_reason = f"feedback_failed_iteration_{iteration}"
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="refinement_history",
                    stage_id=fb_stage.stage_id,
                    data={
                        "iterations": iteration_logs,
                        "termination": termination_reason,
                    },
                )
            )
            return finalize_result(
                tech_input=tech_input,
                template=template,
                ctx=ctx,
                status=fb_stage.status,
                stages=stages,
                artifacts=artifacts,
                validation=ValidationResult(
                    passed=False,
                    failures=(fb_stage.error or "Feedback generation failed",),
                ),
                final_output=current_draft,
                failure_reason=fb_stage.error,
                termination_reason=termination_reason,
            )

        iteration_logs.append(
            {
                "iteration": iteration,
                "feedback": feedback.model_dump(mode="json"),
                "refined": False,
            }
        )

        # Stopping rule 1: no actionable issues remain
        if not feedback.actionable_issues and not feedback.missing_constraints:
            termination_reason = "no_actionable_issues_remaining"
            break

        if ctx.remaining_attempt_capacity() < 1:
            termination_reason = "budget_exhausted_before_refine"
            break

        ref_stage, refined_text = await execute_text_stage(
            ctx=ctx,
            options=final_answer_options(pir),
            stage_id=f"sr_refine_{iteration}",
            name=f"Refine Draft Iteration {iteration}",
            messages=(
                PromptMessage(
                    role="system",
                    content=f"{template.stages['refine']}\n\n{envelope}",
                ),
                PromptMessage(
                    role="user",
                    content="\n\n".join(
                        [
                            wrap_untrusted(
                                "original_task",
                                {
                                    "instruction": pir.original_instruction,
                                    "supplied_context": supplied_ctx,
                                },
                            ),
                            wrap_untrusted("current_draft", current_draft),
                            wrap_untrusted(
                                "actionable_feedback", feedback.model_dump(mode="json")
                            ),
                        ]
                    ),
                ),
            ),
            temperature=tech_input.config.temperature,
        )
        stages.append(ref_stage)
        if refined_text is None:
            termination_reason = f"refine_failed_iteration_{iteration}"
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="refinement_history",
                    stage_id=ref_stage.stage_id,
                    data={
                        "iterations": iteration_logs,
                        "termination": termination_reason,
                    },
                )
            )
            return finalize_result(
                tech_input=tech_input,
                template=template,
                ctx=ctx,
                status=ref_stage.status,
                stages=stages,
                artifacts=artifacts,
                validation=ValidationResult(
                    passed=False, failures=(ref_stage.error or "Refinement failed",)
                ),
                final_output=current_draft,
                failure_reason=ref_stage.error,
                termination_reason=termination_reason,
            )

        iteration_logs[-1]["refined"] = True
        # Stopping rule 2: no-change detection
        if norm_text(refined_text) == norm_text(current_draft):
            current_draft = refined_text
            termination_reason = "no_change_detected"
            break

        current_draft = refined_text
        termination_reason = "max_refinement_iterations_reached"

    artifacts.append(
        IntermediateArtifact(
            artifact_type="refinement_history",
            stage_id="sr_complete",
            data={"iterations": iteration_logs, "termination": termination_reason},
        )
    )

    return finalize_result(
        tech_input=tech_input,
        template=template,
        ctx=ctx,
        status=ExecutionStatus.SUCCEEDED,
        stages=stages,
        artifacts=artifacts,
        validation=ValidationResult(
            passed=True,
            checks=("typed_actionable_feedback", "bounded_refinement_termination"),
        ),
        final_output=current_draft,
        termination_reason=termination_reason,
    )
