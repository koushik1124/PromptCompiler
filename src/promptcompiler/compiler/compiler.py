import hashlib
import json
from typing import Literal

from ..engine.contracts import ExecutionBudget
from ..engine.techniques.base import collect_mandatory_items, wants_structured_json
from ..engine.templates import load_technique_template
from ..pir import PIR
from ..providers.base import GenerationOptions
from ..providers.capabilities import (
    resolve_model_profile,
    validate_options_against_profile,
)
from ..routing.registry import TechniqueId, TechniqueRegistry, default_registry
from ..routing.router import (
    RoutingStatus,
    StrategyPlan,
    analysis_baseline,
)
from .capabilities import RUNTIME_CAPABILITIES, check_runtime_capabilities
from .plan import (
    CompilationStatus,
    CompiledPlan,
    CompiledStage,
    DynamicExpansionSpec,
    OperationType,
    OptimizationReport,
    ServerSecurityLimits,
)
from .validator import validate_compiled_plan


def _compute_plan_id(
    pir: PIR,
    strategy_plan: StrategyPlan,
    options: GenerationOptions,
    budget: ExecutionBudget,
    provider_name: str,
    model_id: str,
) -> str:
    payload = {
        "pir_ref": strategy_plan.pir_reference,
        "techniques": [t.value for t in strategy_plan.selected_techniques],
        "options": options.model_dump(mode="json"),
        "budget": budget.model_dump(mode="json"),
        "provider": provider_name,
        "model": model_id,
    }
    raw = json.dumps(payload, sort_keys=True)
    return "plan-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _default_budget_from_strategy(
    strategy_plan: StrategyPlan, override: ExecutionBudget | None
) -> ExecutionBudget:
    if override is not None:
        return override
    rc = strategy_plan.execution_budget
    return ExecutionBudget(
        max_provider_attempts=rc.max_model_calls,
        max_candidate_generations=rc.max_candidate_generations,
        max_refinement_iterations=rc.max_refinement_iterations,
        max_subproblems=4,
        max_verification_questions=4,
        max_cumulative_tokens=rc.max_estimated_tokens,
    )


def compile_strategy(
    pir: PIR,
    strategy_plan: StrategyPlan,
    *,
    generation_options: GenerationOptions | None = None,
    execution_budget: ExecutionBudget | None = None,
    provider_name: str = "groq",
    model_id: str | None = None,
    registry: TechniqueRegistry | None = None,
    server_limits: ServerSecurityLimits | None = None,
) -> CompiledPlan:
    """Compile a validated PIR and StrategyPlan into an optimized executable CompiledPlan."""
    reg = registry if registry is not None else default_registry()
    eff_model = (
        model_id
        or (generation_options.model if generation_options else None)
        or "qwen/qwen3.8-27b"
    )
    default_fmt: Literal["json_object", "text"] = (
        "json_object" if wants_structured_json(pir) else "text"
    )
    eff_options = generation_options or GenerationOptions(
        temperature=0.0,
        response_format=default_fmt,
        model=eff_model,
    )
    updates: dict[str, object] = {}
    if eff_options.model is None:
        updates["model"] = eff_model
    if eff_options.response_format is None:
        updates["response_format"] = default_fmt
    if updates:
        eff_options = eff_options.model_copy(update=updates)

    profile = resolve_model_profile(provider_name, eff_model)
    budget = _default_budget_from_strategy(strategy_plan, execution_budget)
    include_analysis = strategy_plan.execution_budget.include_analysis_in_budget
    base_calls, base_tok_min, base_tok_max = analysis_baseline(
        strategy_plan.execution_budget, strategy_plan.observed_analysis
    )
    mandatory_items = collect_mandatory_items(pir)
    plan_id = _compute_plan_id(
        pir, strategy_plan, eff_options, budget, provider_name, eff_model
    )
    pir_ref = strategy_plan.pir_reference
    sp_ref = {
        "schema_version": strategy_plan.schema_version,
        "router_version": strategy_plan.router_version,
        "routing_status": strategy_plan.routing_status.value,
    }
    orig_stage_ids = tuple(s.stage_id for s in strategy_plan.proposed_stages)
    runtime_caps = tuple(sorted(RUNTIME_CAPABILITIES))

    def _non_compiled(
        status: CompilationStatus,
        *,
        warnings: tuple[str, ...] = (),
        unsupported: tuple[str, ...] = (),
        reasons: tuple[str, ...] = (),
    ) -> CompiledPlan:
        report = OptimizationReport(
            original_proposed_stages=orig_stage_ids,
            compiled_stages=(),
            shared_operations=(),
            eliminated_redundant_operations=(),
            before_estimated_calls=(base_calls, base_calls),
            after_estimated_calls=(base_calls, base_calls),
            before_estimated_tokens=(base_tok_min, base_tok_max),
            after_estimated_tokens=(base_tok_min, base_tok_max),
            optimization_rationale=reasons
            or ("Plan did not compile to executable stages.",),
            semantic_limitations=strategy_plan.limitations,
        )
        return CompiledPlan(
            plan_id=plan_id,
            pir_reference=pir_ref,
            strategy_plan_reference=sp_ref,
            compilation_status=status,
            selected_techniques=strategy_plan.selected_techniques,
            stages=(),
            stage_dependencies={},
            model_profile=profile,
            generation_options=eff_options,
            required_capabilities=strategy_plan.required_capabilities,
            runtime_capabilities_available=runtime_caps,
            mandatory_constraints=mandatory_items,
            execution_bounds=budget,
            analysis_included_in_budget=include_analysis,
            observed_analysis=strategy_plan.observed_analysis,
            estimated_model_calls=(base_calls, base_calls),
            estimated_tokens=(base_tok_min, base_tok_max),
            optimization_report=report,
            compilation_warnings=warnings,
            unsupported_operations=unsupported,
            infeasibility_reasons=reasons,
        )

    # 1. Propagate Clarification / Infeasible router outcomes
    if strategy_plan.routing_status == RoutingStatus.CLARIFICATION_REQUIRED:
        return _non_compiled(
            CompilationStatus.CLARIFICATION_REQUIRED,
            reasons=strategy_plan.unmet_prerequisites
            or ("Clarification required before compilation.",),
        )
    if strategy_plan.routing_status == RoutingStatus.INFEASIBLE:
        return _non_compiled(
            CompilationStatus.INFEASIBLE,
            reasons=strategy_plan.infeasibility_reasons
            or ("StrategyPlan marked INFEASIBLE.",),
        )

    # 2. Check model capability profile compatibility
    opt_errors = validate_options_against_profile(eff_options, profile)
    if opt_errors:
        return _non_compiled(
            CompilationStatus.REJECTED,
            unsupported=tuple(opt_errors),
            reasons=tuple(opt_errors),
        )

    # 3. Reconcile router capabilities vs runtime capability registry
    cap_status = check_runtime_capabilities(
        strategy_plan.extracted_features,
        strategy_plan.execution_budget.available_capabilities,
    )
    if cap_status.unsupported_requirements:
        return _non_compiled(
            CompilationStatus.INFEASIBLE,
            warnings=cap_status.reasons,
            unsupported=cap_status.unsupported_requirements,
            reasons=cap_status.reasons,
        )

    sel = list(strategy_plan.selected_techniques)
    sel_set = set(sel)

    # 4. Reject incompatible technique compositions
    compat_errors: list[str] = []
    for tid in sel:
        defn = reg.get(tid)
        for inc in defn.incompatible_with:
            if inc in sel_set:
                compat_errors.append(f"{tid.value} is incompatible with {inc.value}")
    if compat_errors:
        return _non_compiled(
            CompilationStatus.REJECTED,
            reasons=tuple(compat_errors),
        )

    # 5. Build optimized executable stage DAG
    stages: list[CompiledStage] = []
    shared_ops: list[str] = []
    eliminated_ops: list[str] = []
    opt_rationale: list[str] = []
    warnings: list[str] = []
    semantic_limits: list[str] = list(strategy_plan.limitations)

    if not profile.known:
        warnings.append(
            f"Model '{eff_model}' has an unverified capability profile; unknown limits remain unverified."
        )

    prompt_inputs: list[str] = []

    if TechniqueId.DYNAMIC_FEW_SHOT in sel_set:
        t_fs = load_technique_template(TechniqueId.DYNAMIC_FEW_SHOT)
        stages.append(
            CompiledStage(
                stage_id="select_examples",
                name="Select Relevant Few-Shot Examples",
                operation_type=OperationType.EXAMPLE_SELECTION,
                source_techniques=(TechniqueId.DYNAMIC_FEW_SHOT,),
                depends_on=(),
                input_artifacts=("pir", "supplied_examples"),
                output_artifact="selected_examples",
                template_id=t_fs.template_id,
                template_version=t_fs.version,
                estimated_calls_min=0,
                estimated_calls_max=0,
                estimated_tokens_min=0,
                estimated_tokens_max=0,
            )
        )
        prompt_inputs.append("selected_examples")
        shared_ops.append("dynamic_few_shot_inlined_into_prompt_construction")
        eliminated_ops.append("separate_few_shot_generation_call")
        opt_rationale.append(
            "Dynamic Few-Shot runs deterministic lexical selection (0 calls) and injects examples into prompt construction."
        )

    if TechniqueId.CONTRASTIVE_PROMPTING in sel_set:
        t_cp = load_technique_template(TechniqueId.CONTRASTIVE_PROMPTING)
        stages.append(
            CompiledStage(
                stage_id="select_contrastive_pairs",
                name="Select or Construct Contrastive Pairs",
                operation_type=OperationType.CONTRASTIVE_PAIR_SELECTION,
                source_techniques=(TechniqueId.CONTRASTIVE_PROMPTING,),
                depends_on=(),
                input_artifacts=("pir",),
                output_artifact="contrastive_pairs",
                template_id=t_cp.template_id,
                template_version=t_cp.version,
                estimated_calls_min=0,
                estimated_calls_max=0,
                estimated_tokens_min=0,
                estimated_tokens_max=0,
            )
        )
        prompt_inputs.append("contrastive_pairs")
        shared_ops.append("contrastive_pairs_inlined_into_prompt_construction")
        eliminated_ops.append("separate_contrastive_generation_call")
        opt_rationale.append(
            "Contrastive Prompting constructs boundary pairs deterministically (0 calls) and embeds them in prompt construction."
        )

    if TechniqueId.META_PROMPTING in sel_set:
        t_mp = load_technique_template(TechniqueId.META_PROMPTING)
        stages.append(
            CompiledStage(
                stage_id="meta_generate_prompt",
                name="Generate & Validate Task-Specific Meta-Prompt",
                operation_type=OperationType.META_PROMPT_GENERATION,
                source_techniques=(TechniqueId.META_PROMPTING,),
                depends_on=(),
                input_artifacts=("pir",),
                output_artifact="validated_meta_guidance",
                template_id=t_mp.template_id,
                template_version=t_mp.version,
                conditional_rule="abort_or_explicit_fallback_if_mandatory_constraints_dropped",
                estimated_calls_min=1,
                estimated_calls_max=1,
                estimated_tokens_min=250,
                estimated_tokens_max=700,
            )
        )
        prompt_inputs.append("validated_meta_guidance")
        shared_ops.append("meta_guidance_shared_with_primary_backbone")
        eliminated_ops.append("separate_meta_prompt_execution_call")
        opt_rationale.append(
            "Meta-Prompting generates validated scaffolding once and feeds it into the shared prompt construction stage."
        )

    # Prompt construction stage (0 calls)
    prompt_deps = tuple(s.stage_id for s in stages)
    prompt_techs = tuple(
        t
        for t in (
            TechniqueId.DIRECT_PROMPTING,
            TechniqueId.DYNAMIC_FEW_SHOT,
            TechniqueId.CONTRASTIVE_PROMPTING,
            TechniqueId.META_PROMPTING,
        )
        if t in sel_set
    )
    stages.append(
        CompiledStage(
            stage_id="construct_prompt",
            name="Construct Protected Execution Prompt",
            operation_type=OperationType.PROMPT_CONSTRUCTION,
            source_techniques=prompt_techs,
            depends_on=prompt_deps,
            input_artifacts=("pir", *prompt_inputs),
            output_artifact="compiled_prompt_bundle",
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_tokens_min=100,
            estimated_tokens_max=400,
        )
    )

    last_draft_stage = "construct_prompt"
    draft_artifact = "compiled_prompt_bundle"
    has_shared_plan_dependence = False

    # Primary generation backbone (choose ONE)
    if TechniqueId.LEAST_TO_MOST in sel_set:
        t_ltm = load_technique_template(TechniqueId.LEAST_TO_MOST)
        max_subs = min(budget.max_subproblems, 4)
        stages.append(
            CompiledStage(
                stage_id="decompose_task",
                name="Decompose Task Into Dependent Subproblems",
                operation_type=OperationType.DECOMPOSITION,
                source_techniques=(TechniqueId.LEAST_TO_MOST,),
                depends_on=("construct_prompt",),
                input_artifacts=("pir", "compiled_prompt_bundle"),
                output_artifact="decomposition_plan",
                template_id=t_ltm.template_id,
                template_version=t_ltm.version,
                estimated_calls_min=1,
                estimated_calls_max=1,
                estimated_tokens_min=250,
                estimated_tokens_max=700,
            )
        )
        stages.append(
            CompiledStage(
                stage_id="solve_subproblems",
                name="Solve Subproblems in Topological Dependency Order",
                operation_type=OperationType.SUBPROBLEM_EXECUTION,
                source_techniques=(TechniqueId.LEAST_TO_MOST,),
                depends_on=("decompose_task",),
                input_artifacts=("compiled_prompt_bundle", "decomposition_plan"),
                output_artifact="subproblem_solutions",
                template_id=t_ltm.template_id,
                template_version=t_ltm.version,
                dynamic_expansion=DynamicExpansionSpec(
                    is_dynamic=True,
                    max_expansions=max_subs,
                    expansion_source="decomposition_plan.subproblems",
                ),
                estimated_calls_min=1,
                estimated_calls_max=max_subs,
                estimated_tokens_min=350,
                estimated_tokens_max=600 * max_subs,
            )
        )
        if TechniqueId.SELF_CONSISTENCY in sel_set:
            t_sc = load_technique_template(TechniqueId.SELF_CONSISTENCY)
            cand_n = max(3, budget.max_candidate_generations)
            has_shared_plan_dependence = True
            warnings.append(
                "Self-Consistency candidates share upstream Least-to-Most decomposition and "
                "subproblem solutions; candidates are not fully independent end-to-end solution paths."
            )
            semantic_limits.append(
                "Self-Consistency samples over shared subproblem solutions (candidate-to-candidate visibility disabled)."
            )
            stages.append(
                CompiledStage(
                    stage_id="generate_candidates",
                    name="Generate Independent Synthesis Candidates",
                    operation_type=OperationType.CANDIDATE_GENERATION,
                    source_techniques=(
                        TechniqueId.SELF_CONSISTENCY,
                        TechniqueId.LEAST_TO_MOST,
                    ),
                    depends_on=("solve_subproblems",),
                    input_artifacts=("compiled_prompt_bundle", "subproblem_solutions"),
                    output_artifact="candidate_answers",
                    template_id=t_sc.template_id,
                    template_version=t_sc.version,
                    dynamic_expansion=DynamicExpansionSpec(
                        is_dynamic=True,
                        max_expansions=cand_n,
                        expansion_source="candidate_count",
                    ),
                    estimated_calls_min=3,
                    estimated_calls_max=cand_n,
                    estimated_tokens_min=900,
                    estimated_tokens_max=700 * cand_n,
                )
            )
            stages.append(
                CompiledStage(
                    stage_id="aggregate_candidates",
                    name="Normalize & Vote Consensus Answer",
                    operation_type=OperationType.CANDIDATE_AGGREGATION,
                    source_techniques=(TechniqueId.SELF_CONSISTENCY,),
                    depends_on=("generate_candidates",),
                    input_artifacts=("candidate_answers",),
                    output_artifact="draft_answer",
                    template_id=t_sc.template_id,
                    template_version=t_sc.version,
                    estimated_calls_min=0,
                    estimated_calls_max=0,
                    estimated_tokens_min=0,
                    estimated_tokens_max=0,
                )
            )
            last_draft_stage = "aggregate_candidates"
            draft_artifact = "draft_answer"
            shared_ops.append("least_to_most_synthesis_shared_with_self_consistency")
            eliminated_ops.append("separate_ltm_synthesis_call")
        else:
            stages.append(
                CompiledStage(
                    stage_id="synthesize_answer",
                    name="Synthesize Final Answer From Subproblems",
                    operation_type=OperationType.PRIMARY_GENERATION,
                    source_techniques=(TechniqueId.LEAST_TO_MOST,),
                    depends_on=("solve_subproblems",),
                    input_artifacts=("compiled_prompt_bundle", "subproblem_solutions"),
                    output_artifact="draft_answer",
                    template_id=t_ltm.template_id,
                    template_version=t_ltm.version,
                    estimated_calls_min=1,
                    estimated_calls_max=1,
                    estimated_tokens_min=300,
                    estimated_tokens_max=900,
                )
            )
            last_draft_stage = "synthesize_answer"
            draft_artifact = "draft_answer"

    elif TechniqueId.PLAN_AND_SOLVE in sel_set:
        t_ps = load_technique_template(TechniqueId.PLAN_AND_SOLVE)
        stages.append(
            CompiledStage(
                stage_id="create_plan",
                name="Create & Validate Execution Plan",
                operation_type=OperationType.PLAN_GENERATION,
                source_techniques=(TechniqueId.PLAN_AND_SOLVE,),
                depends_on=("construct_prompt",),
                input_artifacts=("pir", "compiled_prompt_bundle"),
                output_artifact="execution_plan",
                template_id=t_ps.template_id,
                template_version=t_ps.version,
                conditional_rule="abort_if_plan_omits_mandatory_constraints",
                estimated_calls_min=1,
                estimated_calls_max=1,
                estimated_tokens_min=250,
                estimated_tokens_max=700,
            )
        )
        if TechniqueId.SELF_CONSISTENCY in sel_set:
            t_sc = load_technique_template(TechniqueId.SELF_CONSISTENCY)
            cand_n = max(3, budget.max_candidate_generations)
            has_shared_plan_dependence = True
            warnings.append(
                "Self-Consistency candidates share an upstream ExecutionPlanArtifact; "
                "candidates are not fully independent end-to-end solution paths."
            )
            semantic_limits.append(
                "Candidates execute the shared validated plan independently (no cross-candidate visibility)."
            )
            stages.append(
                CompiledStage(
                    stage_id="generate_candidates",
                    name="Generate Independent Plan-Guided Candidates",
                    operation_type=OperationType.CANDIDATE_GENERATION,
                    source_techniques=(
                        TechniqueId.SELF_CONSISTENCY,
                        TechniqueId.PLAN_AND_SOLVE,
                    ),
                    depends_on=("create_plan",),
                    input_artifacts=("compiled_prompt_bundle", "execution_plan"),
                    output_artifact="candidate_answers",
                    template_id=t_sc.template_id,
                    template_version=t_sc.version,
                    dynamic_expansion=DynamicExpansionSpec(
                        is_dynamic=True,
                        max_expansions=cand_n,
                        expansion_source="candidate_count",
                    ),
                    estimated_calls_min=3,
                    estimated_calls_max=cand_n,
                    estimated_tokens_min=900,
                    estimated_tokens_max=700 * cand_n,
                )
            )
            stages.append(
                CompiledStage(
                    stage_id="aggregate_candidates",
                    name="Normalize & Vote Consensus Answer",
                    operation_type=OperationType.CANDIDATE_AGGREGATION,
                    source_techniques=(TechniqueId.SELF_CONSISTENCY,),
                    depends_on=("generate_candidates",),
                    input_artifacts=("candidate_answers",),
                    output_artifact="draft_answer",
                    template_id=t_sc.template_id,
                    template_version=t_sc.version,
                    estimated_calls_min=0,
                    estimated_calls_max=0,
                    estimated_tokens_min=0,
                    estimated_tokens_max=0,
                )
            )
            last_draft_stage = "aggregate_candidates"
            draft_artifact = "draft_answer"
            shared_ops.append("plan_and_solve_execution_shared_with_self_consistency")
            eliminated_ops.append("separate_plan_and_solve_execute_call")
        else:
            stages.append(
                CompiledStage(
                    stage_id="execute_plan",
                    name="Execute Validated Plan",
                    operation_type=OperationType.PRIMARY_GENERATION,
                    source_techniques=(TechniqueId.PLAN_AND_SOLVE,),
                    depends_on=("create_plan",),
                    input_artifacts=("compiled_prompt_bundle", "execution_plan"),
                    output_artifact="draft_answer",
                    template_id=t_ps.template_id,
                    template_version=t_ps.version,
                    estimated_calls_min=1,
                    estimated_calls_max=1,
                    estimated_tokens_min=350,
                    estimated_tokens_max=1100,
                )
            )
            last_draft_stage = "execute_plan"
            draft_artifact = "draft_answer"

    elif TechniqueId.SELF_CONSISTENCY in sel_set:
        t_sc = load_technique_template(TechniqueId.SELF_CONSISTENCY)
        cand_n = max(3, budget.max_candidate_generations)
        if TechniqueId.META_PROMPTING in sel_set:
            has_shared_plan_dependence = True
            warnings.append(
                "Self-Consistency candidates share upstream Meta-Prompting scaffolding; "
                "candidate answers remain mutually isolated."
            )
        stages.append(
            CompiledStage(
                stage_id="generate_candidates",
                name="Generate Independent Candidate Answers",
                operation_type=OperationType.CANDIDATE_GENERATION,
                source_techniques=(TechniqueId.SELF_CONSISTENCY,),
                depends_on=("construct_prompt",),
                input_artifacts=("compiled_prompt_bundle",),
                output_artifact="candidate_answers",
                template_id=t_sc.template_id,
                template_version=t_sc.version,
                dynamic_expansion=DynamicExpansionSpec(
                    is_dynamic=True,
                    max_expansions=cand_n,
                    expansion_source="candidate_count",
                ),
                estimated_calls_min=3,
                estimated_calls_max=cand_n,
                estimated_tokens_min=900,
                estimated_tokens_max=700 * cand_n,
            )
        )
        stages.append(
            CompiledStage(
                stage_id="aggregate_candidates",
                name="Normalize & Vote Consensus Answer",
                operation_type=OperationType.CANDIDATE_AGGREGATION,
                source_techniques=(TechniqueId.SELF_CONSISTENCY,),
                depends_on=("generate_candidates",),
                input_artifacts=("candidate_answers",),
                output_artifact="draft_answer",
                template_id=t_sc.template_id,
                template_version=t_sc.version,
                estimated_calls_min=0,
                estimated_calls_max=0,
                estimated_tokens_min=0,
                estimated_tokens_max=0,
            )
        )
        last_draft_stage = "aggregate_candidates"
        draft_artifact = "draft_answer"
    else:
        t_dir = load_technique_template(TechniqueId.DIRECT_PROMPTING)
        stages.append(
            CompiledStage(
                stage_id="primary_generate",
                name="Generate Primary Draft Answer",
                operation_type=OperationType.PRIMARY_GENERATION,
                source_techniques=tuple(
                    t
                    for t in (
                        TechniqueId.DIRECT_PROMPTING,
                        TechniqueId.DYNAMIC_FEW_SHOT,
                        TechniqueId.CONTRASTIVE_PROMPTING,
                        TechniqueId.META_PROMPTING,
                    )
                    if t in sel_set
                )
                or (TechniqueId.DIRECT_PROMPTING,),
                depends_on=("construct_prompt",),
                input_artifacts=("compiled_prompt_bundle",),
                output_artifact="draft_answer",
                template_id=t_dir.template_id,
                template_version=t_dir.version,
                estimated_calls_min=1,
                estimated_calls_max=1,
                estimated_tokens_min=300,
                estimated_tokens_max=900,
            )
        )
        last_draft_stage = "primary_generate"
        draft_artifact = "draft_answer"

    # Self-Refine BEFORE Chain-of-Verification so refinement cannot silently invalidate verified claims!
    if TechniqueId.SELF_REFINE in sel_set:
        t_sr = load_technique_template(TechniqueId.SELF_REFINE)
        iters = max(1, budget.max_refinement_iterations)
        shared_ops.append("self_refine_reuses_primary_draft")
        if last_draft_stage != "primary_generate":
            eliminated_ops.append("self_refine_duplicate_initial_draft_call")
            opt_rationale.append(
                "Self-Refine consumes the existing upstream draft without regenerating a duplicate initial draft."
            )
        else:
            opt_rationale.append(
                "Self-Refine consumes the baseline initial draft stage directly."
            )
        stages.append(
            CompiledStage(
                stage_id="refine_feedback",
                name="Generate Actionable Refinement Feedback",
                operation_type=OperationType.FEEDBACK_GENERATION,
                source_techniques=(TechniqueId.SELF_REFINE,),
                depends_on=(last_draft_stage,),
                input_artifacts=("compiled_prompt_bundle", draft_artifact),
                output_artifact="refinement_feedback",
                template_id=t_sr.template_id,
                template_version=t_sr.version,
                dynamic_expansion=DynamicExpansionSpec(
                    is_dynamic=True,
                    max_expansions=iters,
                    expansion_source="refinement_iterations",
                ),
                estimated_calls_min=1,
                estimated_calls_max=iters,
                estimated_tokens_min=250,
                estimated_tokens_max=500 * iters,
                is_mandatory=False,
            )
        )
        stages.append(
            CompiledStage(
                stage_id="refine_apply",
                name="Apply Bounded Refinement",
                operation_type=OperationType.REFINEMENT,
                source_techniques=(TechniqueId.SELF_REFINE,),
                depends_on=("refine_feedback",),
                input_artifacts=(
                    "compiled_prompt_bundle",
                    draft_artifact,
                    "refinement_feedback",
                ),
                output_artifact="refined_answer",
                template_id=t_sr.template_id,
                template_version=t_sr.version,
                conditional_rule="stop_if_no_actionable_issues_or_no_change",
                dynamic_expansion=DynamicExpansionSpec(
                    is_dynamic=True,
                    max_expansions=iters,
                    expansion_source="refinement_iterations",
                ),
                estimated_calls_min=0,
                estimated_calls_max=iters,
                estimated_tokens_min=0,
                estimated_tokens_max=600 * iters,
                is_mandatory=False,
            )
        )
        last_draft_stage = "refine_apply"
        draft_artifact = "refined_answer"

    if TechniqueId.CHAIN_OF_VERIFICATION in sel_set:
        t_cove = load_technique_template(TechniqueId.CHAIN_OF_VERIFICATION)
        max_q = min(budget.max_verification_questions, 4)
        verif_mandatory = (
            strategy_plan.extracted_features.model_verification_required
            or strategy_plan.extracted_features.evidence_requirements.value == "yes"
        )
        shared_ops.append("cove_reuses_existing_draft")
        if last_draft_stage != "primary_generate":
            eliminated_ops.append("cove_duplicate_initial_draft_call")
            opt_rationale.append(
                "Chain-of-Verification reuses the preceding upstream/refined draft so no duplicate initial draft is generated and verified claims are not invalidated by later edits."
            )
        else:
            opt_rationale.append(
                "Chain-of-Verification consumes the baseline initial draft stage directly."
            )
        stages.append(
            CompiledStage(
                stage_id="verify_questions",
                name="Generate Verification Questions",
                operation_type=OperationType.VERIFICATION_QUESTION_GENERATION,
                source_techniques=(TechniqueId.CHAIN_OF_VERIFICATION,),
                depends_on=(last_draft_stage,),
                input_artifacts=("compiled_prompt_bundle", draft_artifact),
                output_artifact="verification_questions",
                template_id=t_cove.template_id,
                template_version=t_cove.version,
                estimated_calls_min=1,
                estimated_calls_max=1,
                estimated_tokens_min=250,
                estimated_tokens_max=600,
                is_mandatory=verif_mandatory,
            )
        )
        stages.append(
            CompiledStage(
                stage_id="verify_answers",
                name="Answer Verification Questions Independently",
                operation_type=OperationType.VERIFICATION_ANSWERING,
                source_techniques=(TechniqueId.CHAIN_OF_VERIFICATION,),
                depends_on=("verify_questions",),
                input_artifacts=("compiled_prompt_bundle", "verification_questions"),
                output_artifact="verification_answers",
                template_id=t_cove.template_id,
                template_version=t_cove.version,
                conditional_rule="factored_independent_from_draft",
                dynamic_expansion=DynamicExpansionSpec(
                    is_dynamic=True,
                    max_expansions=max_q,
                    expansion_source="verification_questions",
                ),
                estimated_calls_min=1,
                estimated_calls_max=max_q,
                estimated_tokens_min=250,
                estimated_tokens_max=450 * max_q,
                is_mandatory=verif_mandatory,
            )
        )
        stages.append(
            CompiledStage(
                stage_id="verify_revise",
                name="Compare Draft & Verification Results and Revise",
                operation_type=OperationType.VERIFICATION_REVISION,
                source_techniques=(TechniqueId.CHAIN_OF_VERIFICATION,),
                depends_on=("verify_answers",),
                input_artifacts=(
                    "compiled_prompt_bundle",
                    draft_artifact,
                    "verification_answers",
                ),
                output_artifact="verified_answer",
                template_id=t_cove.template_id,
                template_version=t_cove.version,
                estimated_calls_min=1,
                estimated_calls_max=1,
                estimated_tokens_min=350,
                estimated_tokens_max=900,
                is_mandatory=verif_mandatory,
            )
        )
        last_draft_stage = "verify_revise"
        draft_artifact = "verified_answer"

    # Final deterministic output validation stage (0 calls)
    stages.append(
        CompiledStage(
            stage_id="validate_final_output",
            name="Validate Final Output Deterministically",
            operation_type=OperationType.OUTPUT_VALIDATION,
            source_techniques=(),
            depends_on=(last_draft_stage,),
            input_artifacts=("pir", draft_artifact),
            output_artifact="validation_report",
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_tokens_min=0,
            estimated_tokens_max=0,
        )
    )

    if has_shared_plan_dependence:
        opt_rationale.append(
            "Shared-plan dependence between Self-Consistency and upstream scaffolding/planning is explicitly disclosed."
        )

    # Calculate before/after call and token comparisons

    standalone_calls_min = base_calls
    standalone_calls_max = base_calls
    standalone_tok_min = base_tok_min
    standalone_tok_max = base_tok_max
    for tid in sel:
        defn = reg.get(tid)
        if tid in (TechniqueId.DYNAMIC_FEW_SHOT, TechniqueId.CONTRASTIVE_PROMPTING):
            # Standalone execution takes 1 call; incremental 0
            standalone_calls_min += 1
            standalone_calls_max += 1
        else:
            standalone_calls_min += defn.estimated_calls_min
            standalone_calls_max += defn.estimated_calls_max
        standalone_tok_min += defn.estimated_token_overhead_min
        standalone_tok_max += defn.estimated_token_overhead_max

    compiled_calls_min = base_calls + sum(s.estimated_calls_min for s in stages)
    compiled_calls_max = base_calls + sum(s.estimated_calls_max for s in stages)
    compiled_tok_min = base_tok_min + sum(s.estimated_tokens_min for s in stages)
    compiled_tok_max = base_tok_max + sum(s.estimated_tokens_max for s in stages)

    report = OptimizationReport(
        original_proposed_stages=orig_stage_ids,
        compiled_stages=tuple(s.stage_id for s in stages),
        shared_operations=tuple(shared_ops),
        eliminated_redundant_operations=tuple(eliminated_ops),
        before_estimated_calls=(standalone_calls_min, standalone_calls_max),
        after_estimated_calls=(compiled_calls_min, compiled_calls_max),
        before_estimated_tokens=(standalone_tok_min, standalone_tok_max),
        after_estimated_tokens=(compiled_tok_min, compiled_tok_max),
        optimization_rationale=tuple(opt_rationale)
        or ("Compiled single-technique execution graph.",),
        semantic_limitations=tuple(semantic_limits),
    )

    stage_deps = {s.stage_id: s.depends_on for s in stages}
    plan = CompiledPlan(
        plan_id=plan_id,
        pir_reference=pir_ref,
        strategy_plan_reference=sp_ref,
        compilation_status=CompilationStatus.COMPILED,
        selected_techniques=tuple(sel),
        stages=tuple(stages),
        stage_dependencies=stage_deps,
        model_profile=profile,
        generation_options=eff_options,
        required_capabilities=strategy_plan.required_capabilities,
        runtime_capabilities_available=runtime_caps,
        mandatory_constraints=mandatory_items,
        execution_bounds=budget,
        analysis_included_in_budget=include_analysis,
        observed_analysis=strategy_plan.observed_analysis,
        estimated_model_calls=(compiled_calls_min, compiled_calls_max),
        estimated_tokens=(compiled_tok_min, compiled_tok_max),
        estimated_future_tokens=(
            compiled_tok_min - base_tok_min,
            compiled_tok_max - base_tok_max,
        ),
        optimization_report=report,
        compilation_warnings=tuple(warnings),
        unsupported_operations=(),
        infeasibility_reasons=(),
    )

    val_errors = validate_compiled_plan(plan, server_limits=server_limits)
    if val_errors:
        return plan.model_copy(
            update={
                "compilation_status": CompilationStatus.INFEASIBLE,
                "infeasibility_reasons": tuple(val_errors),
            }
        )
    return plan
