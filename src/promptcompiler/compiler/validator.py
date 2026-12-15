from collections import deque

from ..engine.templates import load_technique_template
from ..providers.capabilities import validate_options_against_profile
from .capabilities import RUNTIME_CAPABILITIES
from .plan import (
    CompilationStatus,
    CompiledPlan,
    OperationType,
    ServerSecurityLimits,
)


def validate_compiled_plan(
    plan: CompiledPlan,
    *,
    server_limits: ServerSecurityLimits | None = None,
) -> list[str]:
    """Validate structural, dependency, capability, budget, and template invariants before execution."""
    errors: list[str] = []
    limits = server_limits if server_limits is not None else ServerSecurityLimits()

    if plan.compilation_status != CompilationStatus.COMPILED:
        errors.append(f"Plan status is {plan.compilation_status.value}, not COMPILED.")
        return errors

    if not plan.stages:
        errors.append("Compiled plan has zero stages.")
        return errors

    if len(plan.stages) > limits.max_execution_stages_ceiling:
        errors.append(
            f"Stage count ({len(plan.stages)}) exceeds server ceiling ({limits.max_execution_stages_ceiling})."
        )

    if (
        plan.execution_bounds.max_provider_attempts
        > limits.max_provider_attempts_ceiling
    ):
        errors.append(
            f"max_provider_attempts ({plan.execution_bounds.max_provider_attempts}) "
            f"exceeds server ceiling ({limits.max_provider_attempts_ceiling})."
        )

    if (
        plan.execution_bounds.deadline_seconds is not None
        and plan.execution_bounds.deadline_seconds > limits.max_deadline_seconds_ceiling
    ):
        errors.append(
            f"deadline_seconds ({plan.execution_bounds.deadline_seconds}) exceeds "
            f"server ceiling ({limits.max_deadline_seconds_ceiling})."
        )

    # Capability consistency check
    for cap in plan.runtime_capabilities_available:
        if cap not in RUNTIME_CAPABILITIES:
            errors.append(f"Unknown runtime capability declared: '{cap}'.")
    if plan.unsupported_operations:
        errors.append(
            f"Plan contains unsupported operations: {plan.unsupported_operations}"
        )

    # Model profile & options compatibility
    errors.extend(
        validate_options_against_profile(plan.generation_options, plan.model_profile)
    )
    if limits.allowed_models and plan.model_profile.model not in limits.allowed_models:
        errors.append(
            f"Model '{plan.model_profile.model}' is not in server allowed_models."
        )

    # DAG validation, artifact compatibility, and template checks
    by_id = {}
    for st in plan.stages:
        if st.stage_id in by_id:
            errors.append(f"Duplicate compiled stage_id: {st.stage_id}")
        by_id[st.stage_id] = st
        if st.operation_type not in OperationType:
            errors.append(f"Unsupported operation type: {st.operation_type}")
        if st.template_id is not None:
            for tid in st.source_techniques:
                try:
                    tmpl = load_technique_template(tid)
                    if tmpl.template_id == st.template_id and (
                        st.template_version is not None
                        and tmpl.version != st.template_version
                    ):
                        errors.append(
                            f"Template version mismatch for {st.template_id}: "
                            f"expected {tmpl.version}, got {st.template_version}"
                        )
                except FileNotFoundError:
                    errors.append(f"Missing prompt template for {tid.value}")
        if st.dynamic_expansion.is_dynamic:
            src = st.dynamic_expansion.expansion_source
            mx = st.dynamic_expansion.max_expansions
            if (
                src == "candidate_count"
                and mx > plan.execution_bounds.max_candidate_generations
            ):
                errors.append("Candidate dynamic expansion exceeds execution_bounds.")
            elif src == "subproblems" and mx > plan.execution_bounds.max_subproblems:
                errors.append("Subproblem dynamic expansion exceeds execution_bounds.")
            elif (
                src == "verification_questions"
                and mx > plan.execution_bounds.max_verification_questions
            ):
                errors.append(
                    "Verification question expansion exceeds execution_bounds."
                )
            elif (
                src == "refinement_iterations"
                and mx > plan.execution_bounds.max_refinement_iterations
            ):
                errors.append("Refinement dynamic expansion exceeds execution_bounds.")

    indegree: dict[str, int] = {st.stage_id: 0 for st in plan.stages}
    dependents: dict[str, list[str]] = {st.stage_id: [] for st in plan.stages}
    available_artifacts: set[str] = {"pir", "supplied_examples"}

    for st in plan.stages:
        for dep in st.depends_on:
            if dep == st.stage_id:
                errors.append(f"Self-dependency on stage {st.stage_id}")
            elif dep not in by_id:
                errors.append(f"Stage {st.stage_id} depends on unknown stage {dep}")
            else:
                indegree[st.stage_id] += 1
                dependents[dep].append(st.stage_id)

    queue: deque[str] = deque(
        st.stage_id for st in plan.stages if indegree[st.stage_id] == 0
    )
    visited = 0
    while queue:
        cur_id = queue.popleft()
        visited += 1
        cur = by_id[cur_id]
        for req_art in cur.input_artifacts:
            if req_art not in available_artifacts:
                errors.append(
                    f"Stage {cur_id} requires missing upstream artifact '{req_art}'"
                )
        available_artifacts.add(cur.output_artifact)
        for nxt in dependents[cur_id]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if visited != len(plan.stages):
        errors.append("Dependency cycle detected in CompiledPlan stages.")

    # Budget feasibility check (minimum mandatory calls must fit max_provider_attempts!)
    min_calls = plan.estimated_model_calls[0]
    if min_calls > plan.execution_bounds.max_provider_attempts:
        errors.append(
            f"Minimum required model calls ({min_calls}) exceed "
            f"max_provider_attempts ({plan.execution_bounds.max_provider_attempts})."
        )

    return errors
