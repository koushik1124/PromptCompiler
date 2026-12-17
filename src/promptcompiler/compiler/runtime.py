import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import Field

from ..engine.context import ExecutionContext
from ..engine.contracts import (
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
)
from ..engine.techniques.base import (
    build_constraint_envelope,
    build_supplied_context,
    check_text_preserves_constraints,
    collect_mandatory_items,
    contains_override_injection,
    execute_structured_stage,
    execute_text_stage,
    norm_text,
    wants_structured_json,
    wrap_untrusted,
)
from ..engine.techniques.chain_of_verification import (
    VerificationAnswer,
    VerificationPlan,
    VerificationRevision,
)
from ..engine.techniques.contrastive import select_contrastive_pairs
from ..engine.techniques.few_shot import select_relevant_examples
from ..engine.techniques.least_to_most import (
    DecompositionPlan,
    SubproblemSolution,
    validate_and_order_subproblems,
)
from ..engine.techniques.meta import MetaPromptArtifact
from ..engine.techniques.plan_and_solve import ExecutionPlanArtifact
from ..engine.techniques.self_consistency import (
    CandidateAnswer,
    normalize_comparable_answer,
)
from ..engine.techniques.self_refine import RefinementFeedback
from ..engine.templates import load_technique_template
from ..pir import PIR, Contract
from ..providers.base import GenerationOptions
from ..routing.registry import TechniqueId
from .output_validator import FinalOutputValidationReport, validate_final_output
from .plan import (
    CompilationStatus,
    CompiledPlan,
    CompiledStage,
    OperationType,
    ServerSecurityLimits,
)
from .validator import validate_compiled_plan


class RuntimeStatus(StrEnum):
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_LIMITATIONS = "COMPLETED_WITH_LIMITATIONS"
    CLARIFICATION_REQUIRED = "CLARIFICATION_REQUIRED"
    INFEASIBLE = "INFEASIBLE"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    OUTPUT_TRUNCATED = "OUTPUT_TRUNCATED"
    PROVIDER_FAILED = "PROVIDER_FAILED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"
    CANCELLED = "CANCELLED"
    UNSUPPORTED_CAPABILITY = "UNSUPPORTED_CAPABILITY"


class StreamProgressEvent(Contract):
    event_id: str
    event_type: str
    timestamp_utc: str
    stage_id: str | None = None
    detail: str
    data: dict[str, Any] = Field(default_factory=dict)


EventCallback = Callable[[StreamProgressEvent], Awaitable[None] | None]


class CompiledExecutionResult(Contract):
    plan_id: str
    status: RuntimeStatus
    final_output: str | None = None
    stages: tuple[StageRecord, ...] = ()
    artifacts: tuple[IntermediateArtifact, ...] = ()
    validation_report: FinalOutputValidationReport | None = None
    budget: BudgetConsumption
    events: tuple[ExecutionEvent, ...] = ()
    limitations: tuple[str, ...] = ()
    failure_reason: str | None = None
    truncated_stage: str | None = None
    finish_reason: str | None = None
    simulated: bool = False


def _stage_options(
    base_options: GenerationOptions,
    bounds: ExecutionBudget,
    op: OperationType,
) -> GenerationOptions:
    limits = bounds.stage_output_limits
    if limits is None:
        return base_options
    if op == OperationType.VERIFICATION_ANSWERING:
        limit = limits.verification_answer
    elif op == OperationType.FEEDBACK_GENERATION:
        limit = limits.feedback
    elif op in (
        OperationType.META_PROMPT_GENERATION,
        OperationType.DECOMPOSITION,
        OperationType.SUBPROBLEM_EXECUTION,
        OperationType.PLAN_GENERATION,
        OperationType.CANDIDATE_GENERATION,
        OperationType.VERIFICATION_QUESTION_GENERATION,
        OperationType.VERIFICATION_REVISION,
    ):
        limit = limits.structured_intermediate
    else:
        limit = limits.final_answer
    return base_options.model_copy(update={"max_output_tokens": limit})


def _map_exec_status(status: ExecutionStatus) -> RuntimeStatus:
    mapping = {
        ExecutionStatus.SUCCEEDED: RuntimeStatus.COMPLETED,
        ExecutionStatus.UNSUPPORTED_CAPABILITY: RuntimeStatus.UNSUPPORTED_CAPABILITY,
        ExecutionStatus.UNMET_PREREQUISITE: RuntimeStatus.INFEASIBLE,
        ExecutionStatus.BUDGET_EXHAUSTED: RuntimeStatus.BUDGET_EXHAUSTED,
        ExecutionStatus.DEADLINE_EXCEEDED: RuntimeStatus.DEADLINE_EXCEEDED,
        ExecutionStatus.CANCELLED: RuntimeStatus.CANCELLED,
        ExecutionStatus.VALIDATION_FAILED: RuntimeStatus.VALIDATION_FAILED,
        ExecutionStatus.OUTPUT_TRUNCATED: RuntimeStatus.OUTPUT_TRUNCATED,
        ExecutionStatus.PROVIDER_FAILED: RuntimeStatus.PROVIDER_FAILED,
        ExecutionStatus.FAILED: RuntimeStatus.PROVIDER_FAILED,
    }
    return mapping.get(status, RuntimeStatus.PROVIDER_FAILED)


async def _emit(
    callback: EventCallback | None,
    counter: list[int],
    event_type: str,
    detail: str,
    *,
    stage_id: str | None = None,
    data: dict[str, Any] | None = None,
) -> None:
    if callback is None:
        return
    counter[0] += 1
    ev = StreamProgressEvent(
        event_id=f"ev-{counter[0]:04d}",
        event_type=event_type,
        timestamp_utc=datetime.now(UTC).isoformat(),
        stage_id=stage_id,
        detail=detail,
        data=data or {},
    )
    res = callback(ev)
    if asyncio.iscoroutine(res):
        await res


def _build_prompt_bundle_payload(
    *,
    pir: PIR,
    supplied_ctx: list[str],
    envelope: str,
    meta_guidance: dict[str, Any] | None,
    selected_examples: list[dict[str, Any]] | None,
    contrastive_pairs: list[dict[str, Any]] | None,
    max_output_tokens: int | None,
) -> dict[str, Any]:
    system_sections = [
        "Execute the user task accurately while strictly obeying the Protected Constraint Envelope.",
        envelope,
    ]
    if wants_structured_json(pir):
        system_sections.append("Output Requirement: Respond with valid JSON only.")
    if max_output_tokens is not None:
        system_sections.append(
            f"Keep output concise (target <= {max_output_tokens} tokens)."
        )

    user_blocks: list[str] = []
    if meta_guidance is not None:
        user_blocks.append(wrap_untrusted("validated_meta_guidance", meta_guidance))
    if selected_examples:
        user_blocks.append(
            wrap_untrusted(
                "selected_demonstrations",
                [
                    {
                        "id": s["id"],
                        "provenance": s["provenance"],
                        "input": s["input_text"],
                        "output": s["output_text"],
                    }
                    for s in selected_examples
                ],
            )
        )
    if contrastive_pairs:
        user_blocks.append(
            wrap_untrusted(
                "contrastive_pairs",
                [
                    {
                        "id": p["id"],
                        "provenance": p["provenance"],
                        "is_constructed": p["is_constructed"],
                        "ACCEPTABLE": p["positive_example"],
                        "UNACCEPTABLE OUTPUT TO AVOID": p["negative_example"],
                        "why_different": p["difference_explanation"],
                    }
                    for p in contrastive_pairs
                ],
            )
        )
    user_blocks.append(
        wrap_untrusted(
            "task_input",
            {
                "instruction": pir.original_instruction,
                "supplied_context": supplied_ctx,
            },
        )
    )
    return {
        "system_prompt": "\n\n".join(system_sections),
        "user_blocks": user_blocks,
    }


async def execute_compiled_plan(
    plan: CompiledPlan,
    pir: PIR,
    ctx: ExecutionContext,
    *,
    context_items: tuple[str, ...] = (),
    supplied_examples: tuple[ExampleEntry, ...] = (),
    server_limits: ServerSecurityLimits | None = None,
    on_event: EventCallback | None = None,
) -> CompiledExecutionResult:
    """Validate and execute a CompiledPlan DAG through a single shared ExecutionContext."""
    ev_counter = [0]
    limitations: list[str] = list(plan.optimization_report.semantic_limitations)
    limitations.extend(plan.compilation_warnings)

    if plan.compilation_status == CompilationStatus.CLARIFICATION_REQUIRED:
        return CompiledExecutionResult(
            plan_id=plan.plan_id,
            status=RuntimeStatus.CLARIFICATION_REQUIRED,
            budget=ctx.snapshot_budget(),
            events=ctx.events,
            limitations=tuple(limitations),
            failure_reason="Clarification required before execution.",
            simulated=(ctx.provider.name == "fake"),
        )

    if plan.unsupported_operations:
        return CompiledExecutionResult(
            plan_id=plan.plan_id,
            status=RuntimeStatus.UNSUPPORTED_CAPABILITY,
            budget=ctx.snapshot_budget(),
            events=ctx.events,
            limitations=tuple(limitations),
            failure_reason="; ".join(plan.infeasibility_reasons)
            or f"Unsupported operations: {plan.unsupported_operations}",
            simulated=(ctx.provider.name == "fake"),
        )

    val_errors = validate_compiled_plan(plan, server_limits=server_limits)
    if val_errors:
        status = (
            RuntimeStatus.INFEASIBLE
            if plan.compilation_status == CompilationStatus.INFEASIBLE
            else RuntimeStatus.VALIDATION_FAILED
        )
        return CompiledExecutionResult(
            plan_id=plan.plan_id,
            status=status,
            budget=ctx.snapshot_budget(),
            events=ctx.events,
            limitations=tuple(limitations),
            failure_reason="; ".join(val_errors),
            simulated=(ctx.provider.name == "fake"),
        )

    tech_input = TechniqueInput(
        pir=pir,
        context=context_items,
        supplied_examples=supplied_examples,
        config=TechniqueConfig(
            temperature=plan.generation_options.temperature,
            top_p=plan.generation_options.top_p,
            max_output_tokens=plan.generation_options.max_output_tokens,
            candidate_count=plan.execution_bounds.max_candidate_generations,
            max_refinement_iterations=plan.execution_bounds.max_refinement_iterations,
            max_subproblems=plan.execution_bounds.max_subproblems,
            max_verification_questions=plan.execution_bounds.max_verification_questions,
        ),
    )
    envelope = build_constraint_envelope(pir)
    supplied_ctx = build_supplied_context(tech_input)
    mandatory_items = collect_mandatory_items(pir)
    options = plan.generation_options

    stage_records: list[StageRecord] = []
    artifacts: list[IntermediateArtifact] = []
    store: dict[str, Any] = {"pir": pir, "supplied_examples": supplied_examples}
    latest_text: str | None = None
    verified_text_snapshot: str | None = None
    verification_invalidated = False
    validation_report: FinalOutputValidationReport | None = None

    async def _fail_return(
        status: RuntimeStatus, reason: str
    ) -> CompiledExecutionResult:
        trunc_rec = next(
            (
                r
                for r in reversed(stage_records)
                if r.status == ExecutionStatus.OUTPUT_TRUNCATED
            ),
            None,
        )
        await _emit(on_event, ev_counter, "execution_failed", reason)
        return CompiledExecutionResult(
            plan_id=plan.plan_id,
            status=status,
            final_output=latest_text,
            stages=tuple(stage_records),
            artifacts=tuple(artifacts),
            validation_report=validation_report,
            budget=ctx.snapshot_budget(),
            events=ctx.events,
            limitations=tuple(dict.fromkeys(limitations)),
            failure_reason=reason,
            truncated_stage=trunc_rec.stage_id if trunc_rec is not None else None,
            finish_reason=trunc_rec.finish_reason if trunc_rec is not None else None,
            simulated=(ctx.provider.name == "fake"),
        )

    for st in plan.stages:
        await _emit(
            on_event,
            ev_counter,
            "stage_started",
            f"Starting stage '{st.name}' ({st.operation_type.value})",
            stage_id=st.stage_id,
        )

        op = st.operation_type
        options = _stage_options(plan.generation_options, plan.execution_bounds, op)
        if op == OperationType.EXAMPLE_SELECTION:
            selected, rationale = select_relevant_examples(tech_input)
            store[st.output_artifact] = selected
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="few_shot_selection",
                    stage_id=st.stage_id,
                    data={"selected_examples": selected, "rationale": rationale},
                )
            )
            if not selected:
                limitations.append(
                    "No compatible few-shot examples found; prompt constructed without examples."
                )

        elif op == OperationType.CONTRASTIVE_PAIR_SELECTION:
            pairs = [
                p.model_dump(mode="json") for p in select_contrastive_pairs(tech_input)
            ]
            store[st.output_artifact] = pairs
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="contrastive_pairs",
                    stage_id=st.stage_id,
                    data={"pairs": pairs},
                )
            )

        elif op == OperationType.META_PROMPT_GENERATION:
            t_mp = load_technique_template(TechniqueId.META_PROMPTING)
            rec, meta_art = await execute_structured_stage(
                ctx=ctx,
                stage_id=st.stage_id,
                name=st.name,
                messages=(
                    PromptMessage(
                        role="system",
                        content=f"{t_mp.stages['generate_prompt']}\n\n{envelope}",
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
                ),
                model_cls=MetaPromptArtifact,
                options=options,
            )
            stage_records.append(rec)
            if meta_art is None:
                return await _fail_return(
                    _map_exec_status(rec.status),
                    rec.error or "Meta-prompt generation failed.",
                )
            combined_meta = " ".join(
                [
                    meta_art.task_framing,
                    *meta_art.ordered_guidance,
                    *meta_art.preserved_constraints,
                    meta_art.output_format_instructions,
                ]
            )
            missing = check_text_preserves_constraints(combined_meta, mandatory_items)
            if contains_override_injection(combined_meta) or missing:
                reason = (
                    f"Meta-prompt validation failed (missing={missing})"
                    if missing
                    else "Meta-prompt contained policy-override text"
                )
                return await _fail_return(RuntimeStatus.VALIDATION_FAILED, reason)
            meta_dict = meta_art.model_dump(mode="json")
            store[st.output_artifact] = meta_dict
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="generated_meta_prompt",
                    stage_id=st.stage_id,
                    data=meta_dict,
                )
            )

        elif op == OperationType.PROMPT_CONSTRUCTION:
            bundle = _build_prompt_bundle_payload(
                pir=pir,
                supplied_ctx=supplied_ctx,
                envelope=envelope,
                meta_guidance=store.get("validated_meta_guidance"),
                selected_examples=store.get("selected_examples"),
                contrastive_pairs=store.get("contrastive_pairs"),
                max_output_tokens=options.max_output_tokens,
            )
            store[st.output_artifact] = bundle

        elif op == OperationType.PLAN_GENERATION:
            t_ps = load_technique_template(TechniqueId.PLAN_AND_SOLVE)
            rec, exec_plan = await execute_structured_stage(
                ctx=ctx,
                stage_id=st.stage_id,
                name=st.name,
                messages=(
                    PromptMessage(
                        role="system",
                        content=f"{t_ps.stages['create_plan']}\n\n{envelope}",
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
                ),
                model_cls=ExecutionPlanArtifact,
                options=options,
            )
            stage_records.append(rec)
            if exec_plan is None:
                return await _fail_return(
                    _map_exec_status(rec.status),
                    rec.error or "Plan generation failed.",
                )
            combined_plan = " ".join(
                [
                    *exec_plan.variables_and_inputs,
                    *exec_plan.ordered_steps,
                    *exec_plan.constraint_checks,
                ]
            )
            missing = check_text_preserves_constraints(combined_plan, mandatory_items)
            if contains_override_injection(combined_plan) or missing:
                return await _fail_return(
                    RuntimeStatus.VALIDATION_FAILED,
                    f"Plan validation failed (missing={missing})",
                )
            plan_dict = exec_plan.model_dump(mode="json")
            store[st.output_artifact] = plan_dict
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="execution_plan",
                    stage_id=st.stage_id,
                    data=plan_dict,
                )
            )

        elif op == OperationType.DECOMPOSITION:
            t_ltm = load_technique_template(TechniqueId.LEAST_TO_MOST)
            max_subs = st.dynamic_expansion.max_expansions
            rec, decomp = await execute_structured_stage(
                ctx=ctx,
                stage_id=st.stage_id,
                name=st.name,
                messages=(
                    PromptMessage(
                        role="system",
                        content=(
                            f"{t_ltm.stages['decompose']}\n"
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
                ),
                model_cls=DecompositionPlan,
                options=options,
            )
            stage_records.append(rec)
            if decomp is None:
                return await _fail_return(
                    _map_exec_status(rec.status),
                    rec.error or "Decomposition failed.",
                )
            ordered, dag_errors = validate_and_order_subproblems(
                decomp, plan.execution_bounds.max_subproblems
            )
            if ordered is None:
                return await _fail_return(
                    RuntimeStatus.VALIDATION_FAILED, "; ".join(dag_errors)
                )
            store[st.output_artifact] = ordered
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="decomposition_plan",
                    stage_id=st.stage_id,
                    data={"subproblems": [s.model_dump(mode="json") for s in ordered]},
                )
            )

        elif op == OperationType.SUBPROBLEM_EXECUTION:
            t_ltm = load_technique_template(TechniqueId.LEAST_TO_MOST)
            ordered = store["decomposition_plan"]
            max_subs = st.dynamic_expansion.max_expansions
            if len(ordered) > max_subs:
                return await _fail_return(
                    RuntimeStatus.VALIDATION_FAILED,
                    f"Dynamic subproblems ({len(ordered)}) exceed bound ({max_subs}).",
                )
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
                sub_rec, sub_sol = await execute_structured_stage(
                    ctx=ctx,
                    stage_id=f"{st.stage_id}.{sub.id}",
                    name=f"Solve Subproblem {sub.id}",
                    messages=(
                        PromptMessage(
                            role="system",
                            content=f"{t_ltm.stages['solve_subproblem']}\n\n{envelope}",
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
                    ),
                    model_cls=SubproblemSolution,
                    options=options,
                )
                stage_records.append(sub_rec)
                if sub_sol is None:
                    return await _fail_return(
                        _map_exec_status(sub_rec.status),
                        sub_rec.error or f"Subproblem {sub.id} failed.",
                    )
                solutions_by_id[sub.id] = sub_sol
            acc = [
                {
                    "id": s.id,
                    "question": s.question,
                    "depends_on": list(s.depends_on),
                    "answer": solutions_by_id[s.id].answer,
                    "summary": solutions_by_id[s.id].summary,
                }
                for s in ordered
            ]
            store[st.output_artifact] = acc
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="subproblem_solutions",
                    stage_id=st.stage_id,
                    data={"solutions": acc},
                )
            )

        elif op == OperationType.PRIMARY_GENERATION:
            bundle = store["compiled_prompt_bundle"]
            sys_prompt = bundle["system_prompt"]
            user_blocks = list(bundle["user_blocks"])
            if "execution_plan" in st.input_artifacts:
                t_ps = load_technique_template(TechniqueId.PLAN_AND_SOLVE)
                sys_prompt = f"{t_ps.stages['execute_plan']}\n\n{sys_prompt}"
                user_blocks.insert(
                    0,
                    wrap_untrusted("validated_execution_plan", store["execution_plan"]),
                )
            elif "subproblem_solutions" in st.input_artifacts:
                t_ltm = load_technique_template(TechniqueId.LEAST_TO_MOST)
                sys_prompt = f"{t_ltm.stages['synthesize']}\n\n{sys_prompt}"
                user_blocks.append(
                    wrap_untrusted(
                        "accumulated_subproblem_solutions",
                        store["subproblem_solutions"],
                    )
                )
            rec, txt = await execute_text_stage(
                ctx=ctx,
                stage_id=st.stage_id,
                name=st.name,
                messages=(
                    PromptMessage(role="system", content=sys_prompt),
                    PromptMessage(role="user", content="\n\n".join(user_blocks)),
                ),
                options=options,
            )
            stage_records.append(rec)
            if txt is None:
                return await _fail_return(
                    _map_exec_status(rec.status),
                    rec.error or "Primary generation failed.",
                )
            latest_text = txt
            store[st.output_artifact] = txt

        elif op == OperationType.CANDIDATE_GENERATION:
            t_sc = load_technique_template(TechniqueId.SELF_CONSISTENCY)
            bundle = store["compiled_prompt_bundle"]
            sys_prompt = (
                f"{t_sc.stages['generate_candidate']}\n\n{bundle['system_prompt']}"
            )
            user_blocks = list(bundle["user_blocks"])
            if "execution_plan" in st.input_artifacts:
                user_blocks.insert(
                    0,
                    wrap_untrusted("shared_execution_plan", store["execution_plan"]),
                )
            elif "subproblem_solutions" in st.input_artifacts:
                user_blocks.append(
                    wrap_untrusted(
                        "shared_subproblem_solutions", store["subproblem_solutions"]
                    )
                )
            cand_n = min(
                st.dynamic_expansion.max_expansions,
                plan.execution_bounds.max_candidate_generations,
            )
            base_msgs = (
                PromptMessage(role="system", content=sys_prompt),
                PromptMessage(role="user", content="\n\n".join(user_blocks)),
            )

            async def _run_cand(
                idx: int,
                cand_stage_id: str = st.stage_id,
                cand_msgs: tuple[PromptMessage, ...] = base_msgs,
                cand_opts: GenerationOptions = options,
            ) -> tuple[StageRecord, CandidateAnswer | None]:
                rec, cand = await execute_structured_stage(
                    ctx=ctx,
                    stage_id=f"{cand_stage_id}.{idx}",
                    name=f"Independent Candidate {idx}",
                    messages=cand_msgs,
                    model_cls=CandidateAnswer,
                    options=cand_opts,
                )
                await _emit(
                    on_event,
                    ev_counter,
                    "candidate_completed",
                    f"Candidate {idx} finished ({rec.status.value})",
                    stage_id=rec.stage_id,
                    data={"candidate_index": idx, "status": rec.status.value},
                )
                return rec, cand

            if plan.execution_bounds.disable_parallel_stages:
                cand_results = [await _run_cand(i) for i in range(1, cand_n + 1)]
            else:
                cand_results = list(
                    await asyncio.gather(*(_run_cand(i) for i in range(1, cand_n + 1)))
                )
            valid_cands: list[CandidateAnswer] = []
            for rec, cand in cand_results:
                stage_records.append(rec)
                if cand is not None:
                    valid_cands.append(cand)
            if len(valid_cands) < 2:
                first_err = next(
                    (
                        r
                        for r, _ in cand_results
                        if r.status != ExecutionStatus.SUCCEEDED
                    ),
                    None,
                )
                err_status = (
                    _map_exec_status(first_err.status)
                    if first_err is not None
                    else RuntimeStatus.VALIDATION_FAILED
                )
                return await _fail_return(
                    err_status,
                    f"Insufficient valid candidates ({len(valid_cands)} < 2).",
                )
            store[st.output_artifact] = valid_cands
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="candidate_answers",
                    stage_id=st.stage_id,
                    data={
                        "candidates": [c.model_dump(mode="json") for c in valid_cands]
                    },
                )
            )

        elif op == OperationType.CANDIDATE_AGGREGATION:
            valid_cands = store["candidate_answers"]
            is_json = wants_structured_json(pir)
            normed = [
                (
                    c,
                    normalize_comparable_answer(c.final_answer, expect_json=is_json),
                )
                for c in valid_cands
            ]
            counts = Counter(n for _, n in normed)
            top = max(counts.values())
            tied = sorted(k for k, v in counts.items() if v == top)
            winner_norm = next(n for _, n in normed if n in tied)
            winner_raw = next(c.final_answer for c, n in normed if n == winner_norm)
            if len(tied) > 1:
                limitations.append(
                    f"Self-Consistency tie across {tied} ({top} votes each); deterministic tie-break applied."
                )
            latest_text = winner_raw
            store[st.output_artifact] = winner_raw
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="self_consistency_vote",
                    stage_id=st.stage_id,
                    data={
                        "agreement_distribution": dict(counts),
                        "winner_normalized": winner_norm,
                        "is_tie": len(tied) > 1,
                    },
                )
            )

        elif op == OperationType.FEEDBACK_GENERATION:
            # Executed jointly with REFINEMENT stage so loop bounds stay atomic
            store["pending_refine_feedback_stage"] = st

        elif op == OperationType.REFINEMENT:
            fb_stage_def: CompiledStage = store["pending_refine_feedback_stage"]
            t_sr = load_technique_template(TechniqueId.SELF_REFINE)
            draft_key = next(
                k
                for k in st.input_artifacts
                if k != "compiled_prompt_bundle" and k != "refinement_feedback"
            )
            current_draft: str = store[draft_key]
            max_iters = min(
                st.dynamic_expansion.max_expansions,
                plan.execution_bounds.max_refinement_iterations,
            )
            success_criteria = [r.text for r in pir.success_criteria]
            history: list[dict[str, Any]] = []
            stop_reason = "max_refinement_iterations_zero"

            for iteration in range(1, max_iters + 1):
                if ctx.remaining_attempt_capacity() < 1:
                    stop_reason = "budget_exhausted_before_feedback"
                    break
                fb_rec, feedback = await execute_structured_stage(
                    ctx=ctx,
                    stage_id=f"{fb_stage_def.stage_id}.{iteration}",
                    name=f"Refinement Feedback {iteration}",
                    messages=(
                        PromptMessage(
                            role="system",
                            content=f"{t_sr.stages['feedback']}\n\n{envelope}",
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
                    options=_stage_options(
                        plan.generation_options,
                        plan.execution_bounds,
                        fb_stage_def.operation_type,
                    ),
                )
                stage_records.append(fb_rec)
                if feedback is None:
                    return await _fail_return(
                        _map_exec_status(fb_rec.status),
                        fb_rec.error or "Refinement feedback failed.",
                    )
                history.append(
                    {
                        "iteration": iteration,
                        "feedback": feedback.model_dump(mode="json"),
                    }
                )
                if not feedback.actionable_issues and not feedback.missing_constraints:
                    stop_reason = "no_actionable_issues_remaining"
                    await _emit(
                        on_event,
                        ev_counter,
                        "refinement_completed",
                        f"Refinement stopped on iter {iteration}: {stop_reason}",
                        stage_id=fb_rec.stage_id,
                    )
                    break
                if ctx.remaining_attempt_capacity() < 1:
                    stop_reason = "budget_exhausted_before_refine"
                    break
                ref_rec, refined_txt = await execute_text_stage(
                    ctx=ctx,
                    stage_id=f"{st.stage_id}.{iteration}",
                    name=f"Refinement Iteration {iteration}",
                    messages=(
                        PromptMessage(
                            role="system",
                            content=f"{t_sr.stages['refine']}\n\n{envelope}",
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
                                        "actionable_feedback",
                                        feedback.model_dump(mode="json"),
                                    ),
                                ]
                            ),
                        ),
                    ),
                    options=options,
                )
                stage_records.append(ref_rec)
                if refined_txt is None:
                    return await _fail_return(
                        _map_exec_status(ref_rec.status),
                        ref_rec.error or "Refinement failed.",
                    )
                if norm_text(refined_txt) == norm_text(current_draft):
                    current_draft = refined_txt
                    stop_reason = "no_change_detected"
                    await _emit(
                        on_event,
                        ev_counter,
                        "refinement_completed",
                        f"Refinement iter {iteration}: no change detected",
                        stage_id=ref_rec.stage_id,
                    )
                    break
                current_draft = refined_txt
                stop_reason = "max_refinement_iterations_reached"
                await _emit(
                    on_event,
                    ev_counter,
                    "refinement_completed",
                    f"Refinement iter {iteration} applied",
                    stage_id=ref_rec.stage_id,
                )

            if verified_text_snapshot is not None and norm_text(
                current_draft
            ) != norm_text(verified_text_snapshot):
                verification_invalidated = True
                limitations.append(
                    "Subsequent refinement modified previously verified claims; "
                    "earlier verification results marked unresolved."
                )

            latest_text = current_draft
            store[st.output_artifact] = current_draft
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="refinement_history",
                    stage_id=st.stage_id,
                    data={
                        "initial_output": store[draft_key],
                        "deterministic_validation_before": validate_final_output(
                            pir, store[draft_key]
                        ).model_dump(mode="json"),
                        "iterations": history,
                        "termination": stop_reason,
                    },
                )
            )

        elif op == OperationType.VERIFICATION_QUESTION_GENERATION:
            t_cove = load_technique_template(TechniqueId.CHAIN_OF_VERIFICATION)
            draft_key = next(
                k for k in st.input_artifacts if k != "compiled_prompt_bundle"
            )
            draft_val = store[draft_key]
            max_q = plan.execution_bounds.max_verification_questions
            rec, v_plan = await execute_structured_stage(
                ctx=ctx,
                stage_id=st.stage_id,
                name=st.name,
                messages=(
                    PromptMessage(
                        role="system",
                        content=(
                            f"{t_cove.stages['plan_verifications']}\n"
                            f"Generate at most {max_q} verification questions.\n\n{envelope}"
                        ),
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
                                wrap_untrusted("initial_draft", draft_val),
                            ]
                        ),
                    ),
                ),
                model_cls=VerificationPlan,
                options=options,
            )
            stage_records.append(rec)
            if v_plan is None:
                return await _fail_return(
                    _map_exec_status(rec.status),
                    rec.error or "Verification question generation failed.",
                )
            qs = v_plan.questions[:max_q]
            store[st.output_artifact] = qs
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="verification_questions",
                    stage_id=st.stage_id,
                    data={
                        "verification_mode": "supplied_context_and_internal_model_checking",
                        "questions": [q.model_dump(mode="json") for q in qs],
                    },
                )
            )

        elif op == OperationType.VERIFICATION_ANSWERING:
            t_cove = load_technique_template(TechniqueId.CHAIN_OF_VERIFICATION)
            qs = store["verification_questions"][: st.dynamic_expansion.max_expansions]

            async def _ans(
                q_item: Any,
                ans_stage_id: str = st.stage_id,
                ans_sys: str = f"{t_cove.stages['answer_verification_factored']}\n\n{envelope}",
                ans_opts: GenerationOptions = options,
            ) -> tuple[StageRecord, VerificationAnswer | None]:
                return await execute_structured_stage(
                    ctx=ctx,
                    stage_id=f"{ans_stage_id}.{q_item.id}",
                    name=f"Factored Verification {q_item.id}",
                    messages=(
                        PromptMessage(
                            role="system",
                            content=ans_sys,
                        ),
                        PromptMessage(
                            role="user",
                            content=wrap_untrusted(
                                "independent_verification_query",
                                {
                                    "question_id": q_item.id,
                                    "question": q_item.question,
                                    "original_instruction": pir.original_instruction,
                                    "supplied_context": supplied_ctx,
                                },
                            ),
                        ),
                    ),
                    model_cls=VerificationAnswer,
                    options=ans_opts,
                )

            if plan.execution_bounds.disable_parallel_stages:
                ans_pairs = [await _ans(q) for q in qs]
            else:
                ans_pairs = list(await asyncio.gather(*(_ans(q) for q in qs)))
            answers: list[VerificationAnswer] = []
            for rec, ans in ans_pairs:
                stage_records.append(rec)
                if ans is None:
                    return await _fail_return(
                        _map_exec_status(rec.status),
                        rec.error or "Verification answering failed.",
                    )
                answers.append(ans)
            store[st.output_artifact] = answers
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="verification_answers",
                    stage_id=st.stage_id,
                    data={
                        "verification_mode": "supplied_context_and_internal_model_checking",
                        "answers": [a.model_dump(mode="json") for a in answers],
                    },
                )
            )

        elif op == OperationType.VERIFICATION_REVISION:
            t_cove = load_technique_template(TechniqueId.CHAIN_OF_VERIFICATION)
            draft_key = next(
                k
                for k in st.input_artifacts
                if k not in ("compiled_prompt_bundle", "verification_answers")
            )
            rec, revision = await execute_structured_stage(
                ctx=ctx,
                stage_id=st.stage_id,
                name=st.name,
                messages=(
                    PromptMessage(
                        role="system",
                        content=f"{t_cove.stages['compare_and_revise']}\n\n{envelope}",
                    ),
                    PromptMessage(
                        role="user",
                        content="\n\n".join(
                            [
                                wrap_untrusted("initial_draft", store[draft_key]),
                                wrap_untrusted(
                                    "verification_results",
                                    [
                                        a.model_dump(mode="json")
                                        for a in store["verification_answers"]
                                    ],
                                ),
                            ]
                        ),
                    ),
                ),
                model_cls=VerificationRevision,
                options=options,
            )
            stage_records.append(rec)
            if revision is None:
                return await _fail_return(
                    _map_exec_status(rec.status),
                    rec.error or "Verification revision failed.",
                )
            latest_text = revision.revised_answer
            verified_text_snapshot = revision.revised_answer
            verification_invalidated = False
            store[st.output_artifact] = revision.revised_answer
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="verification_report",
                    stage_id=st.stage_id,
                    data={
                        "verification_mode": "supplied_context_and_internal_model_checking",
                        "claims": [
                            c.model_dump(mode="json")
                            for c in revision.claim_assessments
                        ],
                    },
                )
            )
            await _emit(
                on_event,
                ev_counter,
                "verification_completed",
                f"Verification evaluated {len(revision.claim_assessments)} claims",
                stage_id=st.stage_id,
            )

        elif op == OperationType.OUTPUT_VALIDATION:
            validation_report = validate_final_output(pir, latest_text)
            store[st.output_artifact] = validation_report
            artifacts.append(
                IntermediateArtifact(
                    artifact_type="final_output_validation",
                    stage_id=st.stage_id,
                    data=validation_report.model_dump(mode="json"),
                )
            )

        snap = ctx.snapshot_budget()
        await _emit(
            on_event,
            ev_counter,
            "stage_completed",
            f"Completed stage '{st.stage_id}'",
            stage_id=st.stage_id,
        )
        await _emit(
            on_event,
            ev_counter,
            "budget_updated",
            f"attempts={snap.actual_provider_attempts}, est_in={snap.estimated_input_tokens}",
            stage_id=st.stage_id,
            data=snap.model_dump(mode="json"),
        )

    final_status = RuntimeStatus.COMPLETED
    if validation_report is not None and not validation_report.overall_passed:
        final_status = RuntimeStatus.VALIDATION_FAILED
        return await _fail_return(
            final_status, "; ".join(validation_report.deterministic_failures)
        )
    if verification_invalidated:
        final_status = RuntimeStatus.COMPLETED_WITH_LIMITATIONS

    await _emit(
        on_event,
        ev_counter,
        "execution_completed",
        f"Execution finished with status={final_status.value}",
    )
    return CompiledExecutionResult(
        plan_id=plan.plan_id,
        status=final_status,
        final_output=latest_text,
        stages=tuple(stage_records),
        artifacts=tuple(artifacts),
        validation_report=validation_report,
        budget=ctx.snapshot_budget(),
        events=ctx.events,
        limitations=tuple(dict.fromkeys(limitations)),
        simulated=(ctx.provider.name == "fake"),
    )
