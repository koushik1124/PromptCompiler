import hashlib
from enum import StrEnum
from typing import Literal

from ..pir import PIR, Complexity, Contract
from .applicability import (
    ApplicabilityStatus,
    RoutingConfig,
    TechniqueApplicability,
    evaluate_applicability,
)
from .features import TaskFeatures, extract_features
from .registry import (
    TechniqueId,
    TechniqueRegistry,
    default_registry,
)

ROUTER_VERSION: Literal["strategy-router-v1"] = "strategy-router-v1"
ANALYSIS_CALL_COUNT = 1
ANALYSIS_TOKEN_MIN = 900
ANALYSIS_TOKEN_MAX = 2200


class RoutingStatus(StrEnum):
    READY = "READY"
    CLARIFICATION_REQUIRED = "CLARIFICATION_REQUIRED"
    INFEASIBLE = "INFEASIBLE"


class ProposedStage(Contract):
    stage_id: str
    name: str
    technique_id: TechniqueId
    purpose: str
    depends_on: tuple[str, ...] = ()
    shared_with_techniques: tuple[TechniqueId, ...] = ()
    estimated_calls_min: int
    estimated_calls_max: int
    estimated_tokens_min: int
    estimated_tokens_max: int
    executed: Literal[False] = False


class ExcludedTechnique(Contract):
    technique_id: TechniqueId
    status: ApplicabilityStatus
    reasons: tuple[str, ...]


class AnalysisUsage(Contract):
    attempts: int
    reported_tokens: int | None


class StrategyPlan(Contract):
    observed_analysis: AnalysisUsage | None = None
    estimated_future_tokens: tuple[int, int] | None = None
    schema_version: Literal["1.0"] = "1.0"
    router_version: Literal["strategy-router-v1"] = ROUTER_VERSION
    pir_reference: dict[str, str]
    extracted_features: TaskFeatures
    routing_status: RoutingStatus
    selected_techniques: tuple[TechniqueId, ...]
    excluded_techniques: tuple[ExcludedTechnique, ...]
    applicability_results: tuple[TechniqueApplicability, ...]
    selection_rationale: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    proposed_stages: tuple[ProposedStage, ...]
    stage_dependencies: dict[str, tuple[str, ...]]
    expected_model_call_range: tuple[int, int]
    estimated_token_overhead: tuple[int, int]
    execution_budget: RoutingConfig
    analysis_included_in_budget: bool
    budget_feasible: bool
    clarification_required: bool
    clarification_questions: tuple[str, ...]
    unmet_prerequisites: tuple[str, ...]
    infeasibility_reasons: tuple[str, ...]
    limitations: tuple[str, ...]


def _pir_reference(pir: PIR) -> dict[str, str]:
    digest = hashlib.sha256(pir.original_instruction.encode("utf-8")).hexdigest()[:16]
    return {
        "schema_version": pir.schema_version,
        "task_category": pir.task_category.value,
        "original_instruction_sha256": digest,
    }


def analysis_baseline(
    config: RoutingConfig, observed: AnalysisUsage | None
) -> tuple[int, int, int]:
    if config.include_analysis_in_budget:
        if observed is not None:
            tokens = observed.reported_tokens
            if tokens is not None:
                return observed.attempts, tokens, tokens
            return observed.attempts, ANALYSIS_TOKEN_MIN, ANALYSIS_TOKEN_MAX
        return ANALYSIS_CALL_COUNT, ANALYSIS_TOKEN_MIN, ANALYSIS_TOKEN_MAX
    return 0, 0, 0


def _check_compatibility(
    selected: tuple[TechniqueId, ...], registry: TechniqueRegistry
) -> list[str]:
    errors: list[str] = []
    sel_set = set(selected)
    for tid in selected:
        defn = registry.get(tid)
        for incompat in defn.incompatible_with:
            if incompat in sel_set:
                errors.append(f"{tid.value} is incompatible with {incompat.value}")
        for dep in defn.dependencies:
            if dep not in sel_set:
                errors.append(f"{tid.value} requires dependency {dep.value}")
    return errors


def _build_stages(
    selected: tuple[TechniqueId, ...],
    app_by_id: dict[TechniqueId, TechniqueApplicability],
    features: TaskFeatures,
    config: RoutingConfig,
) -> tuple[ProposedStage, ...]:
    sel_set = set(selected)
    stages: list[ProposedStage] = []

    prompt_transforms: list[TechniqueId] = [
        t
        for t in (
            TechniqueId.DYNAMIC_FEW_SHOT,
            TechniqueId.CONTRASTIVE_PROMPTING,
        )
        if t in sel_set
    ]
    transform_tok_min = sum(
        app_by_id[t].estimated_token_overhead_min for t in prompt_transforms
    )
    transform_tok_max = sum(
        app_by_id[t].estimated_token_overhead_max for t in prompt_transforms
    )

    last_gen_stage: str | None = None

    if TechniqueId.META_PROMPTING in sel_set:
        meta_app = app_by_id[TechniqueId.META_PROMPTING]
        stages.append(
            ProposedStage(
                stage_id="meta_scaffold",
                name="Construct Task-Specific Prompt Scaffolding",
                technique_id=TechniqueId.META_PROMPTING,
                purpose=(
                    "Synthesize structured prompt scaffolding preserving all "
                    "mandatory PIR constraints."
                ),
                depends_on=(),
                shared_with_techniques=(),
                estimated_calls_min=1,
                estimated_calls_max=1,
                estimated_tokens_min=meta_app.estimated_token_overhead_min,
                estimated_tokens_max=meta_app.estimated_token_overhead_max,
            )
        )
        last_gen_stage = "meta_scaffold"

    # Primary generation / decomposition stage (single shared base generation!)
    gen_deps = (last_gen_stage,) if last_gen_stage is not None else ()
    if TechniqueId.SELF_CONSISTENCY in sel_set:
        backbone: TechniqueId = TechniqueId.SELF_CONSISTENCY
        # Share generation with Least-to-Most or Plan-and-Solve if also selected
        shared_backbone = [
            t
            for t in (TechniqueId.LEAST_TO_MOST, TechniqueId.PLAN_AND_SOLVE)
            if t in sel_set
        ]
        shared = (*shared_backbone, *prompt_transforms)
        candidates = config.max_candidate_generations
        sc_min = 3
        sc_max = candidates
        sc_tok_min = 900 + transform_tok_min
        sc_tok_max = 1200 * candidates + transform_tok_max
        stages.append(
            ProposedStage(
                stage_id="generate_candidates",
                name="Multi-Path Reasoning Generation & Consensus",
                technique_id=backbone,
                purpose=(
                    f"Generate 3..{candidates} independent reasoning candidates "
                    "using shared decomposition/prompt transforms and select majority consensus."
                ),
                depends_on=gen_deps,
                shared_with_techniques=shared,
                estimated_calls_min=sc_min,
                estimated_calls_max=sc_max,
                estimated_tokens_min=sc_tok_min,
                estimated_tokens_max=sc_tok_max,
            )
        )
        last_gen_stage = "generate_candidates"
    elif TechniqueId.LEAST_TO_MOST in sel_set:
        ltm_app = app_by_id[TechniqueId.LEAST_TO_MOST]
        stages.append(
            ProposedStage(
                stage_id="decompose_subproblems",
                name="Sequential Subproblem Decomposition & Solve",
                technique_id=TechniqueId.LEAST_TO_MOST,
                purpose="Decompose into ordered subproblems and solve sequentially.",
                depends_on=gen_deps,
                shared_with_techniques=tuple(prompt_transforms),
                estimated_calls_min=ltm_app.estimated_calls_min,
                estimated_calls_max=ltm_app.estimated_calls_max,
                estimated_tokens_min=ltm_app.estimated_token_overhead_min
                + transform_tok_min,
                estimated_tokens_max=ltm_app.estimated_token_overhead_max
                + transform_tok_max,
            )
        )
        last_gen_stage = "decompose_subproblems"
    elif TechniqueId.PLAN_AND_SOLVE in sel_set:
        ps_app = app_by_id[TechniqueId.PLAN_AND_SOLVE]
        stages.append(
            ProposedStage(
                stage_id="plan_and_execute",
                name="Plan-and-Solve Execution",
                technique_id=TechniqueId.PLAN_AND_SOLVE,
                purpose="Formulate explicit plan variables/steps, then execute.",
                depends_on=gen_deps,
                shared_with_techniques=tuple(prompt_transforms),
                estimated_calls_min=ps_app.estimated_calls_min,
                estimated_calls_max=ps_app.estimated_calls_max,
                estimated_tokens_min=ps_app.estimated_token_overhead_min
                + transform_tok_min,
                estimated_tokens_max=ps_app.estimated_token_overhead_max
                + transform_tok_max,
            )
        )
        last_gen_stage = "plan_and_execute"
    elif TechniqueId.DIRECT_PROMPTING in sel_set:
        dp_app = app_by_id[TechniqueId.DIRECT_PROMPTING]
        stages.append(
            ProposedStage(
                stage_id="direct_generate",
                name="Direct Execution",
                technique_id=TechniqueId.DIRECT_PROMPTING,
                purpose="Single-pass execution preserving explicit constraints.",
                depends_on=gen_deps,
                shared_with_techniques=tuple(prompt_transforms),
                estimated_calls_min=1,
                estimated_calls_max=1,
                estimated_tokens_min=dp_app.estimated_token_overhead_min
                + transform_tok_min
                + 300,
                estimated_tokens_max=dp_app.estimated_token_overhead_max
                + transform_tok_max
                + 900,
            )
        )
        last_gen_stage = "direct_generate"
    else:
        # Initial draft when only verification or refinement techniques are selected
        first_tech = (
            TechniqueId.CHAIN_OF_VERIFICATION
            if TechniqueId.CHAIN_OF_VERIFICATION in sel_set
            else TechniqueId.SELF_REFINE
        )
        shared_draft = [
            t
            for t in (
                TechniqueId.CHAIN_OF_VERIFICATION,
                TechniqueId.SELF_REFINE,
            )
            if t in sel_set and t != first_tech
        ]
        stages.append(
            ProposedStage(
                stage_id="initial_draft",
                name="Initial Candidate Draft",
                technique_id=first_tech,
                purpose="Generate baseline draft response (shared across post-generation stages).",
                depends_on=gen_deps,
                shared_with_techniques=(*shared_draft, *prompt_transforms),
                estimated_calls_min=1,
                estimated_calls_max=1,
                estimated_tokens_min=400 + transform_tok_min,
                estimated_tokens_max=1100 + transform_tok_max,
            )
        )
        last_gen_stage = "initial_draft"

    if TechniqueId.CHAIN_OF_VERIFICATION in sel_set:
        mode = (
            "external retrieval verification"
            if features.external_verification_required
            else "internal model checking"
        )
        # Baseline draft is already generated in the preceding stage -> no double-counting
        stages.append(
            ProposedStage(
                stage_id="verify_and_revise",
                name="Chain-of-Verification Check & Revision",
                technique_id=TechniqueId.CHAIN_OF_VERIFICATION,
                purpose=(
                    f"Run verification questions via {mode} and revise unsupported claims."
                ),
                depends_on=(last_gen_stage,),
                shared_with_techniques=(),
                estimated_calls_min=3,
                estimated_calls_max=6,
                estimated_tokens_min=1000,
                estimated_tokens_max=3400,
            )
        )
        last_gen_stage = "verify_and_revise"

    if TechniqueId.SELF_REFINE in sel_set:
        iters = config.max_refinement_iterations
        # Shares initial draft stage -> adds only bounded critique/refine calls (1..iters)
        stages.append(
            ProposedStage(
                stage_id="iterative_refinement",
                name="Bounded Self-Refine Critique & Polish",
                technique_id=TechniqueId.SELF_REFINE,
                purpose=(
                    f"Evaluate draft against actionable criteria and refine "
                    f"(1..{iters} bounded iterations)."
                ),
                depends_on=(last_gen_stage,),
                shared_with_techniques=(),
                estimated_calls_min=1,
                estimated_calls_max=max(1, 2 * iters),
                estimated_tokens_min=450,
                estimated_tokens_max=1100 * max(1, iters),
            )
        )

    return tuple(stages)


def _totals_for_stages(
    stages: tuple[ProposedStage, ...],
    config: RoutingConfig,
    observed_analysis: AnalysisUsage | None = None,
) -> tuple[tuple[int, int], tuple[int, int], bool]:
    base_calls, base_tok_min, base_tok_max = analysis_baseline(
        config, observed_analysis
    )
    min_calls = base_calls + sum(s.estimated_calls_min for s in stages)
    max_calls = base_calls + sum(s.estimated_calls_max for s in stages)
    min_tokens = base_tok_min + sum(s.estimated_tokens_min for s in stages)
    max_tokens = base_tok_max + sum(s.estimated_tokens_max for s in stages)
    feasible = (
        max_calls <= config.max_model_calls
        and max_tokens <= config.max_estimated_tokens
        and len(stages) <= config.max_execution_stages
    )
    return (min_calls, max_calls), (min_tokens, max_tokens), feasible


def _default_limitations(config: RoutingConfig) -> tuple[str, ...]:
    return (
        "Milestone 2 produces a deterministic proposed strategy plan only; multi-technique compiled execution remains Milestone 4.",
        "Individual techniques are implemented in promptcompiler.engine for single-technique execution without public REST execution.",
        "Future consumption is estimated. Analysis uses reported consumption when available and static estimates otherwise.",
        (
            "Budget includes PIR analysis."
            if config.include_analysis_in_budget
            else "Budget covers post-analysis execution stages only (analysis call excluded)."
        ),
    )


def route_strategy(
    pir: PIR,
    config: RoutingConfig | None = None,
    *,
    registry: TechniqueRegistry | None = None,
    observed_analysis: AnalysisUsage | None = None,
) -> StrategyPlan:
    """Deterministically route a validated PIR into a budget-aware StrategyPlan."""
    cfg = config if config is not None else RoutingConfig()
    reg = registry if registry is not None else default_registry()
    features = extract_features(pir, cfg.available_capabilities)
    applicability = evaluate_applicability(reg, pir, features, cfg)
    app_by_id = {res.technique_id: res for res in applicability}

    base_calls, base_tok_min, base_tok_max = analysis_baseline(cfg, observed_analysis)

    def _excluded_from(
        selected: tuple[TechniqueId, ...], extra_reasons: dict[TechniqueId, str]
    ) -> tuple[ExcludedTechnique, ...]:
        sel_set = set(selected)
        out: list[ExcludedTechnique] = []
        for res in applicability:
            if res.technique_id in sel_set:
                continue
            reasons = list(res.unmet_prerequisites) + list(res.exclusion_reasons)
            if res.technique_id in extra_reasons:
                reasons.append(extra_reasons[res.technique_id])
            if not reasons:
                reasons.append(res.rule_rationale)
            out.append(
                ExcludedTechnique(
                    technique_id=res.technique_id,
                    status=res.status,
                    reasons=tuple(reasons),
                )
            )
        return tuple(out)

    # 1. Clarification gate: never plan execution for blocked or contradictory PIRs
    questions = tuple(a.question for a in pir.ambiguities if a.question is not None)
    if (
        not features.has_primary_objective
        or features.blocking_ambiguities
        or features.contradictions
        or features.missing_mandatory_inputs
    ):
        unmet = (
            *features.blocking_ambiguities,
            *features.contradictions,
            *(
                f"Missing mandatory input: {m}"
                for m in features.missing_mandatory_inputs
            ),
        )
        return StrategyPlan(
            pir_reference=_pir_reference(pir),
            observed_analysis=observed_analysis,
            extracted_features=features,
            routing_status=RoutingStatus.CLARIFICATION_REQUIRED,
            selected_techniques=(),
            excluded_techniques=_excluded_from((), {}),
            applicability_results=applicability,
            selection_rationale=(
                (
                    "Execution planning halted because the PIR contains blocking "
                    "ambiguities, unresolved contradictions, missing objective, or "
                    "missing mandatory inputs."
                ),
            ),
            required_capabilities=features.required_capabilities,
            proposed_stages=(),
            stage_dependencies={},
            expected_model_call_range=(base_calls, base_calls),
            estimated_token_overhead=(base_tok_min, base_tok_max),
            execution_budget=cfg,
            analysis_included_in_budget=cfg.include_analysis_in_budget,
            budget_feasible=(
                base_calls <= cfg.max_model_calls
                and base_tok_max <= cfg.max_estimated_tokens
            ),
            clarification_required=True,
            clarification_questions=questions,
            unmet_prerequisites=unmet,
            infeasibility_reasons=(),
            limitations=_default_limitations(cfg),
        )

    # 2. Mandatory capability / external verification feasibility gate
    infeasible_reasons: list[str] = []
    unmet_prereqs: list[str] = []
    if (
        any(
            o.mechanism == "external" and o.requirement.strength == "mandatory"
            for o in features.verification_obligations
        )
        and not cfg.available_capabilities
    ):
        unmet_prereqs.append("No external verification capability supplied")
        infeasible_reasons.append(
            "External verification requires a retrieval capability."
        )
    if features.unresolved_verification:
        unmet_prereqs.extend(features.unresolved_verification)
        infeasible_reasons.extend(
            f"Unresolved mandatory verification: {item}"
            for item in features.unresolved_verification
        )
    if features.unmet_required_capabilities:
        for cap in features.unmet_required_capabilities:
            unmet_prereqs.append(f"Missing mandatory capability: {cap}")
        infeasible_reasons.append(
            "Mandatory external capabilities are unavailable in available_capabilities."
        )

    cove_app = app_by_id[TechniqueId.CHAIN_OF_VERIFICATION]
    if (
        features.model_verification_required
        and cove_app.status == ApplicabilityStatus.BLOCKED_PREREQUISITE
    ):
        unmet_prereqs.extend(cove_app.unmet_prerequisites)
        infeasible_reasons.append(
            "Mandatory external verification cannot run without required retrieval capabilities."
        )

    if infeasible_reasons:
        return StrategyPlan(
            pir_reference=_pir_reference(pir),
            observed_analysis=observed_analysis,
            extracted_features=features,
            routing_status=RoutingStatus.INFEASIBLE,
            selected_techniques=(),
            excluded_techniques=_excluded_from((), {}),
            applicability_results=applicability,
            selection_rationale=(
                (
                    "Task is infeasible because mandatory capabilities or "
                    "verification prerequisites are unmet."
                ),
            ),
            required_capabilities=features.required_capabilities,
            proposed_stages=(),
            stage_dependencies={},
            expected_model_call_range=(base_calls, base_calls),
            estimated_token_overhead=(base_tok_min, base_tok_max),
            execution_budget=cfg,
            analysis_included_in_budget=cfg.include_analysis_in_budget,
            budget_feasible=base_calls <= cfg.max_model_calls
            and base_tok_max <= cfg.max_estimated_tokens,
            clarification_required=False,
            clarification_questions=(),
            unmet_prerequisites=tuple(dict.fromkeys(unmet_prereqs)),
            infeasibility_reasons=tuple(dict.fromkeys(infeasible_reasons)),
            limitations=_default_limitations(cfg),
        )

    # 3. Assemble candidate techniques (prefer least complex satisfying strategy)
    extra_exclusions: dict[TechniqueId, str] = {}
    rationale: list[str] = []

    def is_app(tid: TechniqueId) -> bool:
        return app_by_id[tid].status == ApplicabilityStatus.APPLICABLE

    selected: list[TechniqueId] = []
    mandatory_techniques: set[TechniqueId] = set()

    if is_app(TechniqueId.DIRECT_PROMPTING):
        selected.append(TechniqueId.DIRECT_PROMPTING)
        rationale.append(app_by_id[TechniqueId.DIRECT_PROMPTING].rule_rationale)
        if features.verification_obligations:
            rationale.extend(
                f"Local validation: {o.check}"
                for o in features.verification_obligations
                if o.mechanism in ("structural", "source_grounding")
            )
        # Allow zero-extra-call prompt transforms when explicitly supported
        if is_app(TechniqueId.DYNAMIC_FEW_SHOT):
            selected.append(TechniqueId.DYNAMIC_FEW_SHOT)
            rationale.append(app_by_id[TechniqueId.DYNAMIC_FEW_SHOT].rule_rationale)
        if is_app(TechniqueId.CONTRASTIVE_PROMPTING):
            selected.append(TechniqueId.CONTRASTIVE_PROMPTING)
            rationale.append(
                app_by_id[TechniqueId.CONTRASTIVE_PROMPTING].rule_rationale
            )
    else:
        # Single-prompt transforms (0 extra calls)
        if is_app(TechniqueId.DYNAMIC_FEW_SHOT):
            selected.append(TechniqueId.DYNAMIC_FEW_SHOT)
            rationale.append(app_by_id[TechniqueId.DYNAMIC_FEW_SHOT].rule_rationale)
        if is_app(TechniqueId.CONTRASTIVE_PROMPTING):
            selected.append(TechniqueId.CONTRASTIVE_PROMPTING)
            rationale.append(
                app_by_id[TechniqueId.CONTRASTIVE_PROMPTING].rule_rationale
            )

        # Decomposition / reasoning backbone (never combine Least-to-Most and Plan-and-Solve)
        if is_app(TechniqueId.LEAST_TO_MOST):
            selected.append(TechniqueId.LEAST_TO_MOST)
            rationale.append(app_by_id[TechniqueId.LEAST_TO_MOST].rule_rationale)
            if is_app(TechniqueId.PLAN_AND_SOLVE):
                extra_exclusions[TechniqueId.PLAN_AND_SOLVE] = (
                    "Excluded to avoid redundant decomposition alongside Least-to-Most."
                )
        elif is_app(TechniqueId.PLAN_AND_SOLVE):
            selected.append(TechniqueId.PLAN_AND_SOLVE)
            rationale.append(app_by_id[TechniqueId.PLAN_AND_SOLVE].rule_rationale)

        # Meta-prompting for complex or richly constrained structured/creative tasks
        if is_app(TechniqueId.META_PROMPTING) and (
            features.task_complexity == Complexity.COMPLEX
            or (
                features.creativity_requirements.value == "yes"
                and features.structured_output_requirements.value == "yes"
            )
            or features.mandatory_constraint_count >= 3
        ):
            selected.append(TechniqueId.META_PROMPTING)
            rationale.append(app_by_id[TechniqueId.META_PROMPTING].rule_rationale)

        # Multi-candidate consensus for comparable reasoning tasks
        if is_app(TechniqueId.SELF_CONSISTENCY):
            selected.append(TechniqueId.SELF_CONSISTENCY)
            rationale.append(app_by_id[TechniqueId.SELF_CONSISTENCY].rule_rationale)

        # Verification stage (mandatory if explicit verification or evidence required)
        if is_app(TechniqueId.CHAIN_OF_VERIFICATION):
            selected.append(TechniqueId.CHAIN_OF_VERIFICATION)
            rationale.append(
                app_by_id[TechniqueId.CHAIN_OF_VERIFICATION].rule_rationale
            )
            if (
                features.model_verification_required
                or features.evidence_requirements.value == "yes"
            ):
                mandatory_techniques.add(TechniqueId.CHAIN_OF_VERIFICATION)

        # Bounded self-refinement (skip if verification + consensus already cover checks on non-creative tasks)
        if is_app(TechniqueId.SELF_REFINE) and (
            features.creativity_requirements.value == "yes"
            or TechniqueId.CHAIN_OF_VERIFICATION not in selected
        ):
            selected.append(TechniqueId.SELF_REFINE)
            rationale.append(app_by_id[TechniqueId.SELF_REFINE].rule_rationale)

        # Fallback if no multi-stage technique was applicable
        if not any(
            t in selected
            for t in (
                TechniqueId.LEAST_TO_MOST,
                TechniqueId.PLAN_AND_SOLVE,
                TechniqueId.SELF_CONSISTENCY,
                TechniqueId.CHAIN_OF_VERIFICATION,
                TechniqueId.SELF_REFINE,
            )
        ):
            selected.append(TechniqueId.DIRECT_PROMPTING)
            rationale.append(
                "No multi-stage technique triggered; using direct generation with applicable prompt transforms."
            )

    # 4. Budget-aware pruning of OPTIONAL enhancements only (never discard mandatory verification!)
    optional_prune_order = (
        TechniqueId.SELF_CONSISTENCY,
        TechniqueId.META_PROMPTING,
        TechniqueId.SELF_REFINE,
        TechniqueId.CHAIN_OF_VERIFICATION,
        TechniqueId.DYNAMIC_FEW_SHOT,
        TechniqueId.CONTRASTIVE_PROMPTING,
    )
    current = list(selected)
    stages = _build_stages(tuple(current), app_by_id, features, cfg)
    call_range, tok_range, feasible = _totals_for_stages(stages, cfg, observed_analysis)

    if not feasible:
        for opt in optional_prune_order:
            if opt in current and opt not in mandatory_techniques:
                # Ensure at least one generation technique remains if pruning removes the only multi-stage item
                remaining = [t for t in current if t != opt]
                has_exec = any(
                    t in remaining
                    for t in (
                        TechniqueId.DIRECT_PROMPTING,
                        TechniqueId.LEAST_TO_MOST,
                        TechniqueId.PLAN_AND_SOLVE,
                        TechniqueId.SELF_CONSISTENCY,
                        TechniqueId.CHAIN_OF_VERIFICATION,
                        TechniqueId.SELF_REFINE,
                    )
                )
                if not has_exec:
                    # Only degrade to Direct Prompting if verification is NOT mandatory
                    remaining.append(TechniqueId.DIRECT_PROMPTING)
                current = remaining
                extra_exclusions[opt] = (
                    "Pruned optional enhancement to stay within configured execution budget."
                )
                stages = _build_stages(tuple(current), app_by_id, features, cfg)
                call_range, tok_range, feasible = _totals_for_stages(
                    stages, cfg, observed_analysis
                )
                if feasible:
                    break

    # 5. Compatibility & dependency verification
    compat_errors = _check_compatibility(tuple(current), reg)
    if compat_errors or not feasible:
        reasons = list(compat_errors)
        if not feasible:
            reasons.append(
                f"Minimum mandatory strategy requires {call_range[0]}..{call_range[1]} calls, "
                f"{tok_range[0]}..{tok_range[1]} tokens, and {len(stages)} stages, exceeding "
                f"budget (max_calls={cfg.max_model_calls}, max_tokens={cfg.max_estimated_tokens}, "
                f"max_stages={cfg.max_execution_stages})."
            )
        return StrategyPlan(
            pir_reference=_pir_reference(pir),
            observed_analysis=observed_analysis,
            extracted_features=features,
            routing_status=RoutingStatus.INFEASIBLE,
            selected_techniques=(),
            excluded_techniques=_excluded_from((), extra_exclusions),
            applicability_results=applicability,
            selection_rationale=tuple(rationale),
            required_capabilities=features.required_capabilities,
            proposed_stages=(),
            stage_dependencies={},
            expected_model_call_range=call_range,
            estimated_token_overhead=tok_range,
            estimated_future_tokens=(
                tok_range[0] - base_tok_min,
                tok_range[1] - base_tok_max,
            ),
            execution_budget=cfg,
            analysis_included_in_budget=cfg.include_analysis_in_budget,
            budget_feasible=feasible,
            clarification_required=False,
            clarification_questions=(),
            unmet_prerequisites=tuple(reasons),
            infeasibility_reasons=tuple(reasons),
            limitations=_default_limitations(cfg),
        )

    stage_deps = {s.stage_id: s.depends_on for s in stages}
    return StrategyPlan(
        pir_reference=_pir_reference(pir),
        observed_analysis=observed_analysis,
        extracted_features=features,
        routing_status=RoutingStatus.READY,
        selected_techniques=tuple(current),
        excluded_techniques=_excluded_from(tuple(current), extra_exclusions),
        applicability_results=applicability,
        selection_rationale=tuple(rationale),
        required_capabilities=features.required_capabilities,
        proposed_stages=stages,
        stage_dependencies=stage_deps,
        expected_model_call_range=call_range,
        estimated_token_overhead=tok_range,
        estimated_future_tokens=(
            tok_range[0] - base_tok_min,
            tok_range[1] - base_tok_max,
        ),
        execution_budget=cfg,
        analysis_included_in_budget=cfg.include_analysis_in_budget,
        budget_feasible=True,
        clarification_required=False,
        clarification_questions=(),
        unmet_prerequisites=(),
        infeasibility_reasons=(),
        limitations=_default_limitations(cfg),
    )
