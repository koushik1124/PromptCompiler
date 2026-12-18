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


class MetaPromptArtifact(Contract):
    task_framing: str = Field(min_length=1)
    ordered_guidance: tuple[str, ...] = Field(min_length=1)
    preserved_constraints: tuple[str, ...]
    output_format_instructions: str = Field(min_length=1)


async def run_meta_prompting(
    tech_input: TechniqueInput, ctx: ExecutionContext
) -> TechniqueResult:
    """Two-stage model-generated prompt construction, validation, and protected execution."""
    template = load_technique_template(TechniqueId.META_PROMPTING)
    pir = tech_input.pir
    envelope = build_constraint_envelope(pir)
    supplied_ctx = build_supplied_context(tech_input)
    mandatory_items = collect_mandatory_items(pir)

    stages: list[StageRecord] = []
    artifacts: list[IntermediateArtifact] = []

    # Stage 1: Generate task-specific MetaPromptArtifact
    gen_messages = (
        PromptMessage(
            role="system",
            content=f"{template.stages['generate_prompt']}\n\n{envelope}",
        ),
        PromptMessage(
            role="user",
            content=wrap_untrusted(
                "meta_prompt_source",
                {
                    "original_instruction": pir.original_instruction,
                    "task_category": pir.task_category.value,
                    "mandatory_constraints": list(mandatory_items),
                    "supplied_context": supplied_ctx,
                },
            ),
        ),
    )
    gen_stage, meta_artifact = await execute_structured_stage(
        ctx=ctx,
        stage_id="meta_generate_prompt",
        name="Generate Task-Specific Prompt",
        messages=gen_messages,
        model_cls=MetaPromptArtifact,
        temperature=tech_input.config.temperature,
    )
    stages.append(gen_stage)

    if meta_artifact is None:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=gen_stage.status,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False,
                failures=(gen_stage.error or "Meta-prompt generation failed",),
            ),
            failure_reason=gen_stage.error,
        )

    artifacts.append(
        IntermediateArtifact(
            artifact_type="generated_meta_prompt",
            stage_id="meta_generate_prompt",
            data=meta_artifact.model_dump(mode="json"),
        )
    )

    # Stage 2: Deterministic constraint & boundary validation
    combined_meta_text = " ".join(
        [
            meta_artifact.task_framing,
            *meta_artifact.ordered_guidance,
            *meta_artifact.preserved_constraints,
            meta_artifact.output_format_instructions,
        ]
    )
    val_failures: list[str] = []
    val_checks: list[str] = [
        "checked_policy_override_phrases",
        "checked_mandatory_constraint_preservation",
    ]
    if contains_override_injection(combined_meta_text):
        val_failures.append("Generated prompt contained policy-override phrase")
    missing = check_text_preserves_constraints(combined_meta_text, mandatory_items)
    if missing:
        val_failures.append(
            f"Generated prompt weakened or dropped mandatory constraints: {missing}"
        )

    if val_failures:
        artifacts.append(
            IntermediateArtifact(
                artifact_type="meta_prompt_validation",
                stage_id="meta_validate_prompt",
                data={"passed": False, "failures": val_failures},
            )
        )
        if not tech_input.config.fallback_to_direct_on_meta_invalid:
            return finalize_result(
                tech_input=tech_input,
                template=template,
                ctx=ctx,
                status=ExecutionStatus.VALIDATION_FAILED,
                stages=stages,
                artifacts=artifacts,
                validation=ValidationResult(
                    passed=False, checks=tuple(val_checks), failures=tuple(val_failures)
                ),
                failure_reason="; ".join(val_failures),
                termination_reason="Meta-prompt validation failed without fallback configured",
            )
        # Explicit protected fallback execution
        exec_system = (
            f"{envelope}\n\n[EXPLICIT FALLBACK EXECUTION]\n"
            "Generated scaffold failed validation; execute directly under the Protected Constraint Envelope."
        )
        exec_user = wrap_untrusted(
            "meta_fallback_task",
            {"instruction": pir.original_instruction, "supplied_context": supplied_ctx},
        )
        fb_stage, fb_out = await execute_text_stage(
            ctx=ctx,
            options=final_answer_options(pir),
            stage_id="meta_fallback_execute",
            name="Protected Direct Fallback Execution",
            messages=(
                PromptMessage(role="system", content=exec_system),
                PromptMessage(role="user", content=exec_user),
            ),
            temperature=tech_input.config.temperature,
        )
        stages.append(fb_stage)
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=fb_stage.status,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=fb_out is not None,
                checks=tuple(val_checks),
                failures=tuple(val_failures),
            ),
            final_output=fb_out,
            failure_reason=fb_stage.error,
            termination_reason="Executed explicit fallback after meta-prompt validation failure",
        )

    artifacts.append(
        IntermediateArtifact(
            artifact_type="meta_prompt_validation",
            stage_id="meta_validate_prompt",
            data={"passed": True, "failures": []},
        )
    )

    # Stage 3: Execute validated prompt inside Protected Constraint Envelope
    exec_system = f"{template.stages['execute_prompt']}\n\n{envelope}"
    exec_user = "\n\n".join(
        [
            wrap_untrusted(
                "validated_meta_guidance", meta_artifact.model_dump(mode="json")
            ),
            wrap_untrusted(
                "task_input",
                {
                    "instruction": pir.original_instruction,
                    "supplied_context": supplied_ctx,
                },
            ),
        ]
    )
    exec_stage, final_out = await execute_text_stage(
        ctx=ctx,
        options=final_answer_options(pir),
        stage_id="meta_execute_prompt",
        name="Execute Validated Meta-Prompt",
        messages=(
            PromptMessage(role="system", content=exec_system),
            PromptMessage(role="user", content=exec_user),
        ),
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
            passed=final_out is not None, checks=tuple(val_checks)
        ),
        final_output=final_out,
        failure_reason=exec_stage.error,
    )
