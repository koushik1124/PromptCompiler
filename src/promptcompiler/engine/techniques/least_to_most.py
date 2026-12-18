from collections import deque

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
    wrap_untrusted,
)


class SubproblemSpec(Contract):
    id: str = Field(pattern=r"^[a-zA-Z0-9._-]+$")
    question: str = Field(min_length=1)
    depends_on: tuple[str, ...] = ()


class DecompositionPlan(Contract):
    subproblems: tuple[SubproblemSpec, ...] = Field(min_length=1)


class SubproblemSolution(Contract):
    subproblem_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    summary: str = Field(min_length=1)


def validate_and_order_subproblems(
    plan: DecompositionPlan, max_subproblems: int
) -> tuple[list[SubproblemSpec] | None, list[str]]:
    """Validate unique IDs, bounds, dependency references, and topological DAG order."""
    errors: list[str] = []
    if len(plan.subproblems) > max_subproblems:
        errors.append(
            f"Decomposition produced {len(plan.subproblems)} subproblems, "
            f"exceeding max_subproblems={max_subproblems}"
        )
        return None, errors

    by_id: dict[str, SubproblemSpec] = {}
    for sub in plan.subproblems:
        if sub.id in by_id:
            errors.append(f"Duplicate subproblem id: {sub.id}")
        by_id[sub.id] = sub
    if errors:
        return None, errors

    indegree: dict[str, int] = {sub.id: 0 for sub in plan.subproblems}
    dependents: dict[str, list[str]] = {sub.id: [] for sub in plan.subproblems}
    for sub in plan.subproblems:
        for dep in sub.depends_on:
            if dep == sub.id:
                errors.append(f"Self-dependency on subproblem {sub.id}")
            elif dep not in by_id:
                errors.append(
                    f"Subproblem {sub.id} references unknown dependency {dep}"
                )
            else:
                indegree[sub.id] += 1
                dependents[dep].append(sub.id)
    if errors:
        return None, errors

    queue: deque[str] = deque(
        sub.id for sub in plan.subproblems if indegree[sub.id] == 0
    )
    ordered: list[SubproblemSpec] = []
    while queue:
        cur = queue.popleft()
        ordered.append(by_id[cur])
        for nxt in dependents[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(ordered) != len(plan.subproblems):
        errors.append("Dependency cycle detected in subproblem decomposition")
        return None, errors
    return ordered, []


async def run_least_to_most(
    tech_input: TechniqueInput, ctx: ExecutionContext
) -> TechniqueResult:
    """Decompose into dependent subproblems, solve in dependency order, and synthesize."""
    template = load_technique_template(TechniqueId.LEAST_TO_MOST)
    pir = tech_input.pir
    envelope = build_constraint_envelope(pir)
    supplied_ctx = build_supplied_context(tech_input)
    max_subs = min(tech_input.config.max_subproblems, ctx.budget.max_subproblems)

    stages: list[StageRecord] = []
    artifacts: list[IntermediateArtifact] = []

    # Stage 1: Decompose
    decomp_messages = (
        PromptMessage(
            role="system",
            content=(
                f"{template.stages['decompose']}\n"
                f"Produce at most {max_subs} subproblems.\n\n{envelope}"
            ),
        ),
        PromptMessage(
            role="user",
            content=wrap_untrusted(
                "least_to_most_task",
                {
                    "instruction": pir.original_instruction,
                    "supplied_context": supplied_ctx,
                },
            ),
        ),
    )
    decomp_stage, decomp_plan = await execute_structured_stage(
        ctx=ctx,
        stage_id="ltm_decompose",
        name="Decompose Into Dependent Subproblems",
        messages=decomp_messages,
        model_cls=DecompositionPlan,
        temperature=tech_input.config.temperature,
    )
    stages.append(decomp_stage)

    if decomp_plan is None:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=decomp_stage.status,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False, failures=(decomp_stage.error or "Decomposition failed",)
            ),
            failure_reason=decomp_stage.error,
        )

    ordered, dag_errors = validate_and_order_subproblems(decomp_plan, max_subs)
    artifacts.append(
        IntermediateArtifact(
            artifact_type="decomposition_plan",
            stage_id="ltm_decompose",
            data={
                "subproblems": [
                    s.model_dump(mode="json") for s in decomp_plan.subproblems
                ],
                "valid_dag": ordered is not None,
                "errors": dag_errors,
            },
        )
    )
    if ordered is None:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=ExecutionStatus.VALIDATION_FAILED,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False,
                checks=("validated_subproblem_dag",),
                failures=tuple(dag_errors),
            ),
            failure_reason="; ".join(dag_errors),
        )

    # Stage 2: Solve subproblems sequentially in topological dependency order
    solutions_by_id: dict[str, SubproblemSolution] = {}
    for sub in ordered:
        dep_payload = {
            dep_id: {
                "question": next(s.question for s in ordered if s.id == dep_id),
                "answer": solutions_by_id[dep_id].answer,
                "summary": solutions_by_id[dep_id].summary,
            }
            for dep_id in sub.depends_on
        }
        sub_messages = (
            PromptMessage(
                role="system",
                content=f"{template.stages['solve_subproblem']}\n\n{envelope}",
            ),
            PromptMessage(
                role="user",
                content="\n\n".join(
                    [
                        wrap_untrusted(
                            "target_subproblem",
                            {
                                "subproblem_id": sub.id,
                                "question": sub.question,
                                "depends_on": list(sub.depends_on),
                                "original_instruction": pir.original_instruction,
                                "supplied_context": supplied_ctx,
                            },
                        ),
                        wrap_untrusted("dependency_solutions", dep_payload),
                    ]
                ),
            ),
        )
        sub_stage, sub_sol = await execute_structured_stage(
            ctx=ctx,
            stage_id=f"ltm_solve_{sub.id}",
            name=f"Solve Subproblem {sub.id}",
            messages=sub_messages,
            model_cls=SubproblemSolution,
            temperature=tech_input.config.temperature,
        )
        stages.append(sub_stage)
        if sub_sol is None:
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="subproblem_solutions",
                    stage_id=sub_stage.stage_id,
                    data={
                        "completed": {
                            k: v.model_dump(mode="json")
                            for k, v in solutions_by_id.items()
                        },
                        "failed_subproblem": sub.id,
                    },
                )
            )
            return finalize_result(
                tech_input=tech_input,
                template=template,
                ctx=ctx,
                status=sub_stage.status,
                stages=stages,
                artifacts=artifacts,
                validation=ValidationResult(
                    passed=False,
                    checks=("validated_subproblem_dag",),
                    failures=(sub_stage.error or f"Subproblem {sub.id} failed",),
                ),
                failure_reason=f"Required subproblem {sub.id} failed: {sub_stage.error}",
            )
        solutions_by_id[sub.id] = sub_sol

    artifacts.append(
        IntermediateArtifact(
            artifact_type="subproblem_solutions",
            stage_id="ltm_solve_all",
            data={
                "ordered_ids": [s.id for s in ordered],
                "solutions": {
                    k: v.model_dump(mode="json") for k, v in solutions_by_id.items()
                },
            },
        )
    )

    # Stage 3: Final synthesis
    synth_messages = (
        PromptMessage(
            role="system",
            content=f"{template.stages['synthesize']}\n\n{envelope}",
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
                    wrap_untrusted(
                        "accumulated_subproblem_solutions",
                        [
                            {
                                "id": sub.id,
                                "question": sub.question,
                                "depends_on": list(sub.depends_on),
                                "answer": solutions_by_id[sub.id].answer,
                                "summary": solutions_by_id[sub.id].summary,
                            }
                            for sub in ordered
                        ],
                    ),
                ]
            ),
        ),
    )
    synth_stage, final_out = await execute_text_stage(
        ctx=ctx,
        options=final_answer_options(pir),
        stage_id="ltm_synthesize",
        name="Synthesize Final Answer",
        messages=synth_messages,
        temperature=tech_input.config.temperature,
    )
    stages.append(synth_stage)

    return finalize_result(
        tech_input=tech_input,
        template=template,
        ctx=ctx,
        status=synth_stage.status,
        stages=stages,
        artifacts=artifacts,
        validation=ValidationResult(
            passed=final_out is not None,
            checks=("validated_subproblem_dag", "sequential_dependency_order_executed"),
        ),
        final_output=final_out,
        failure_reason=synth_stage.error,
    )
