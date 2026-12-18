import json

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
    execute_text_stage,
    final_answer_options,
    finalize_result,
    wants_structured_json,
    wrap_untrusted,
)


async def run_direct_prompting(
    tech_input: TechniqueInput, ctx: ExecutionContext
) -> TechniqueResult:
    """Single-call baseline execution preserving explicit constraints and supplied context."""
    template = load_technique_template(TechniqueId.DIRECT_PROMPTING)
    pir = tech_input.pir
    envelope = build_constraint_envelope(pir)
    supplied_ctx = build_supplied_context(tech_input)
    is_json = wants_structured_json(pir)

    system_parts = [template.stages["execute"], envelope]
    if is_json:
        system_parts.append("Output Requirement: Respond with valid JSON only.")
    if tech_input.config.max_output_tokens is not None:
        system_parts.append(
            f"Keep output concise (target <= {tech_input.config.max_output_tokens} tokens)."
        )

    user_payload: dict[str, object] = {
        "instruction": pir.original_instruction,
        "supplied_context": supplied_ctx,
    }
    messages = (
        PromptMessage(role="system", content="\n\n".join(system_parts)),
        PromptMessage(
            role="user", content=wrap_untrusted("direct_task_input", user_payload)
        ),
    )

    stages: list[StageRecord] = []
    artifacts: list[IntermediateArtifact] = []
    stage, output = await execute_text_stage(
        ctx=ctx,
        options=final_answer_options(pir),
        stage_id="direct_execute",
        name="Direct Generation",
        messages=messages,
        temperature=tech_input.config.temperature,
    )
    stages.append(stage)

    if output is None:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=stage.status,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False, failures=(stage.error or "Failed",)
            ),
            failure_reason=stage.error,
        )

    structured: dict[str, object] | None = None
    checks: list[str] = ["single_generation_call_completed"]
    failures: list[str] = []
    final_status = ExecutionStatus.SUCCEEDED

    if is_json:
        try:
            loaded = json.loads(output)
            if isinstance(loaded, dict):
                structured = loaded
                checks.append("valid_json_object_output")
            else:
                failures.append("Expected JSON object output")
                final_status = ExecutionStatus.VALIDATION_FAILED
        except json.JSONDecodeError:
            failures.append(
                "Structured JSON output requested but response was not valid JSON"
            )
            final_status = ExecutionStatus.VALIDATION_FAILED

    return finalize_result(
        tech_input=tech_input,
        template=template,
        ctx=ctx,
        status=final_status,
        stages=stages,
        artifacts=artifacts,
        validation=ValidationResult(
            passed=not failures, checks=tuple(checks), failures=tuple(failures)
        ),
        final_output=output,
        structured_output=structured,
        failure_reason="; ".join(failures) if failures else None,
    )
