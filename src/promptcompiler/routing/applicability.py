from collections.abc import Callable
from enum import StrEnum

from pydantic import Field

from ..pir import PIR, Category, Complexity, Contract
from .features import TaskFeatures
from .registry import TechniqueDefinition, TechniqueId, TechniqueRegistry


class ApplicabilityStatus(StrEnum):
    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"
    BLOCKED_PREREQUISITE = "blocked_prerequisite"
    EXCLUDED = "excluded"


class RoutingConfig(Contract):
    max_model_calls: int = Field(default=8, ge=1, le=50)
    max_estimated_tokens: int = Field(default=16000, ge=200, le=500000)
    max_refinement_iterations: int = Field(default=2, ge=0, le=5)
    max_candidate_generations: int = Field(default=3, ge=1, le=10)
    max_execution_stages: int = Field(default=6, ge=1, le=12)
    available_capabilities: tuple[str, ...] = ()
    include_analysis_in_budget: bool = True


class TechniqueApplicability(Contract):
    technique_id: TechniqueId
    status: ApplicabilityStatus
    supporting_features: tuple[str, ...]
    matched_conditions: tuple[str, ...]
    unmet_prerequisites: tuple[str, ...]
    exclusion_reasons: tuple[str, ...]
    rule_rationale: str
    estimated_calls_min: int
    estimated_calls_max: int
    estimated_token_overhead_min: int
    estimated_token_overhead_max: int


RuleFn = Callable[
    [PIR, TaskFeatures, RoutingConfig, TechniqueDefinition], TechniqueApplicability
]


def _blocked_task(features: TaskFeatures) -> bool:
    return (
        not features.has_primary_objective
        or bool(features.blocking_ambiguities)
        or bool(features.contradictions)
        or bool(features.missing_mandatory_inputs)
    )


def evaluate_direct_prompting(
    pir: PIR,
    features: TaskFeatures,
    config: RoutingConfig,
    defn: TechniqueDefinition,
) -> TechniqueApplicability:
    if _blocked_task(features):
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.EXCLUDED,
            supporting_features=(),
            matched_conditions=(),
            unmet_prerequisites=("Clear unblocked objective and inputs",),
            exclusion_reasons=(
                "Task has blocking ambiguity, contradiction, or missing input",
            ),
            rule_rationale="Direct execution is blocked until clarification questions are resolved.",
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    multi_stage_triggers: list[str] = []
    if features.decomposability.value == "yes":
        multi_stage_triggers.append("decomposable_task")
    if features.model_verification_required or features.unresolved_verification:
        multi_stage_triggers.append("mandatory_verification")
    if features.evidence_requirements.value == "yes":
        multi_stage_triggers.append("evidence_requirements")
    if features.reasoning_requirements.value == "yes" and features.task_complexity in (
        Complexity.MODERATE,
        Complexity.COMPLEX,
    ):
        multi_stage_triggers.append("non_trivial_reasoning")

    if multi_stage_triggers:
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.NOT_APPLICABLE,
            supporting_features=(),
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=tuple(multi_stage_triggers),
            rule_rationale=(
                "Direct prompting alone is insufficient because task exhibits "
                + ", ".join(multi_stage_triggers)
                + "."
            ),
            estimated_calls_min=defn.estimated_calls_min,
            estimated_calls_max=defn.estimated_calls_max,
            estimated_token_overhead_min=defn.estimated_token_overhead_min,
            estimated_token_overhead_max=defn.estimated_token_overhead_max,
        )

    return TechniqueApplicability(
        technique_id=defn.id,
        status=ApplicabilityStatus.APPLICABLE,
        supporting_features=(
            f"task_complexity={features.task_complexity.value}",
            f"objective_count={features.objective_count}",
        ),
        matched_conditions=("simple_or_self_contained_task",),
        unmet_prerequisites=(),
        exclusion_reasons=(),
        rule_rationale=(
            "Task is self-contained without decomposition, external evidence, or "
            "mandatory multi-pass verification requirements; direct prompting minimizes overhead."
        ),
        estimated_calls_min=1,
        estimated_calls_max=1,
        estimated_token_overhead_min=defn.estimated_token_overhead_min,
        estimated_token_overhead_max=defn.estimated_token_overhead_max,
    )


def evaluate_meta_prompting(
    pir: PIR,
    features: TaskFeatures,
    config: RoutingConfig,
    defn: TechniqueDefinition,
) -> TechniqueApplicability:
    matched: list[str] = []
    if features.task_complexity in (Complexity.MODERATE, Complexity.COMPLEX):
        matched.append(f"task_complexity={features.task_complexity.value}")
    if features.mandatory_constraint_count >= 2:
        matched.append(f"mandatory_constraints={features.mandatory_constraint_count}")
    if features.objective_count >= 2:
        matched.append(f"objective_count={features.objective_count}")
    if features.creativity_requirements.value == "yes" and (
        features.structured_output_requirements.value == "yes"
        or features.mandatory_constraint_count >= 1
    ):
        matched.append("structured_creative_scaffolding")

    if not matched:
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.NOT_APPLICABLE,
            supporting_features=(),
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=("simple_task_without_scaffolding_need",),
            rule_rationale=(
                "Task has simple structure and few constraints; custom meta-prompt "
                "scaffolding would add unnecessary token overhead."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    return TechniqueApplicability(
        technique_id=defn.id,
        status=ApplicabilityStatus.APPLICABLE,
        supporting_features=tuple(matched),
        matched_conditions=("task_specific_instruction_scaffolding",),
        unmet_prerequisites=(),
        exclusion_reasons=(),
        rule_rationale=(
            "Task combines multiple constraints, complexity, or structured creative "
            "specifications where tailored prompt scaffolding preserves requirements."
        ),
        estimated_calls_min=defn.estimated_calls_min,
        estimated_calls_max=defn.estimated_calls_max,
        estimated_token_overhead_min=defn.estimated_token_overhead_min,
        estimated_token_overhead_max=defn.estimated_token_overhead_max,
    )


def evaluate_dynamic_few_shot(
    pir: PIR,
    features: TaskFeatures,
    config: RoutingConfig,
    defn: TechniqueDefinition,
) -> TechniqueApplicability:
    if features.available_examples.value != "yes":
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.BLOCKED_PREREQUISITE,
            supporting_features=(),
            matched_conditions=(),
            unmet_prerequisites=("Relevant available examples in PIR context/inputs",),
            exclusion_reasons=(),
            rule_rationale=(
                "No demonstration examples were supplied in available_context or "
                "provided inputs; router refuses to assume an external example store."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    return TechniqueApplicability(
        technique_id=defn.id,
        status=ApplicabilityStatus.APPLICABLE,
        supporting_features=features.available_examples.evidence,
        matched_conditions=("supplied_examples_present",),
        unmet_prerequisites=(),
        exclusion_reasons=(),
        rule_rationale="Relevant demonstration examples are available in the PIR.",
        estimated_calls_min=0,
        estimated_calls_max=0,
        estimated_token_overhead_min=defn.estimated_token_overhead_min,
        estimated_token_overhead_max=defn.estimated_token_overhead_max,
    )


def evaluate_contrastive_prompting(
    pir: PIR,
    features: TaskFeatures,
    config: RoutingConfig,
    defn: TechniqueDefinition,
) -> TechniqueApplicability:
    matched: list[str] = []
    if features.has_negative_constraints:
        matched.append("explicit_negative_constraints")
    if features.structured_output_requirements.value == "yes":
        matched.append("structured_output_boundary")
    if (
        features.mandatory_constraint_count >= 2
        and features.creativity_requirements.value != "yes"
    ):
        matched.append(f"strict_constraints={features.mandatory_constraint_count}")

    if not matched:
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.NOT_APPLICABLE,
            supporting_features=(),
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=("no_meaningful_valid_vs_invalid_boundary",),
            rule_rationale=(
                "No strict negative constraints or rigid output boundaries require "
                "contrastive acceptable vs. unacceptable demonstrations."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    return TechniqueApplicability(
        technique_id=defn.id,
        status=ApplicabilityStatus.APPLICABLE,
        supporting_features=tuple(matched),
        matched_conditions=("valid_vs_invalid_output_distinction",),
        unmet_prerequisites=(),
        exclusion_reasons=(),
        rule_rationale=(
            "Explicit negative constraints or strict format boundaries benefit from "
            "contrasting compliant versus non-compliant output patterns."
        ),
        estimated_calls_min=0,
        estimated_calls_max=0,
        estimated_token_overhead_min=defn.estimated_token_overhead_min,
        estimated_token_overhead_max=defn.estimated_token_overhead_max,
    )


def evaluate_least_to_most(
    pir: PIR,
    features: TaskFeatures,
    config: RoutingConfig,
    defn: TechniqueDefinition,
) -> TechniqueApplicability:
    if features.decomposability.value != "yes":
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.NOT_APPLICABLE,
            supporting_features=(),
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=("task_not_decomposable",),
            rule_rationale="Task does not exhibit decomposable multi-part structure.",
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )
    if features.sequential_dependencies.value != "yes":
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.NOT_APPLICABLE,
            supporting_features=features.decomposability.evidence,
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=("no_sequential_subproblem_dependencies",),
            rule_rationale=(
                "Task is decomposable but lacks sequential dependencies across subproblems."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    return TechniqueApplicability(
        technique_id=defn.id,
        status=ApplicabilityStatus.APPLICABLE,
        supporting_features=(
            *features.decomposability.evidence,
            *features.sequential_dependencies.evidence,
        ),
        matched_conditions=("decomposable_with_dependent_subproblems",),
        unmet_prerequisites=(),
        exclusion_reasons=(),
        rule_rationale=(
            "Task decomposes into sequentially dependent subproblems where intermediate "
            "outputs feed later stages."
        ),
        estimated_calls_min=defn.estimated_calls_min,
        estimated_calls_max=defn.estimated_calls_max,
        estimated_token_overhead_min=defn.estimated_token_overhead_min,
        estimated_token_overhead_max=defn.estimated_token_overhead_max,
    )


def evaluate_plan_and_solve(
    pir: PIR,
    features: TaskFeatures,
    config: RoutingConfig,
    defn: TechniqueDefinition,
) -> TechniqueApplicability:
    if features.decomposability.value != "yes":
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.NOT_APPLICABLE,
            supporting_features=(),
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=("task_not_decomposable",),
            rule_rationale="Task does not require multi-step planning decomposition.",
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    matched: list[str] = []
    if features.reasoning_requirements.value == "yes":
        matched.append("reasoning_requirements")
    if features.sequential_dependencies.value == "yes":
        matched.append("sequential_dependencies")
    if features.task_complexity == Complexity.COMPLEX:
        matched.append("task_complexity=complex")
    if features.task_category in (
        Category.SOFTWARE,
        Category.ANALYSIS,
        Category.RESEARCH,
    ):
        matched.append(f"task_category={features.task_category.value}")

    if not matched:
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.NOT_APPLICABLE,
            supporting_features=features.decomposability.evidence,
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=("no_reasoning_or_planning_signal",),
            rule_rationale=(
                "Task does not involve structured reasoning or engineering planning."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    return TechniqueApplicability(
        technique_id=defn.id,
        status=ApplicabilityStatus.APPLICABLE,
        supporting_features=(*features.decomposability.evidence, *matched),
        matched_conditions=("decomposable_reasoning_or_planning",),
        unmet_prerequisites=(),
        exclusion_reasons=(),
        rule_rationale=(
            "Explicit planning before execution organizes variables, steps, and "
            "constraints for analytical or engineering tasks."
        ),
        estimated_calls_min=defn.estimated_calls_min,
        estimated_calls_max=defn.estimated_calls_max,
        estimated_token_overhead_min=defn.estimated_token_overhead_min,
        estimated_token_overhead_max=defn.estimated_token_overhead_max,
    )


def evaluate_self_consistency(
    pir: PIR,
    features: TaskFeatures,
    config: RoutingConfig,
    defn: TechniqueDefinition,
) -> TechniqueApplicability:
    if (
        features.creativity_requirements.value == "yes"
        or features.objective_answer_comparability.value == "no"
    ):
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.EXCLUDED,
            supporting_features=features.creativity_requirements.evidence,
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=(
                "Open-ended or creative task outputs lack objective consensus comparability",
            ),
            rule_rationale=(
                "Self-Consistency is excluded because majority consensus has no "
                "meaningful interpretation on open-ended creative tasks."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    if (
        features.objective_answer_comparability.value != "yes"
        or features.reasoning_requirements.value != "yes"
    ):
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.NOT_APPLICABLE,
            supporting_features=(),
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=("requires_comparable_reasoning_task",),
            rule_rationale=(
                "Task lacks both analytical reasoning requirements and objectively "
                "comparable candidate outputs."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    if config.max_candidate_generations < 3 or config.max_model_calls < 3:
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.BLOCKED_PREREQUISITE,
            supporting_features=features.objective_answer_comparability.evidence,
            matched_conditions=(),
            unmet_prerequisites=(
                "Candidate generation budget >= 3 and max_model_calls >= 3",
            ),
            exclusion_reasons=(),
            rule_rationale=(
                "Self-Consistency requires at least 3 candidate generations and call budget."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    candidates = config.max_candidate_generations
    return TechniqueApplicability(
        technique_id=defn.id,
        status=ApplicabilityStatus.APPLICABLE,
        supporting_features=(
            *features.reasoning_requirements.evidence,
            *features.objective_answer_comparability.evidence,
        ),
        matched_conditions=("comparable_reasoning_candidates",),
        unmet_prerequisites=(),
        exclusion_reasons=(),
        rule_rationale=(
            "Task requires reasoning with objectively comparable answers, enabling "
            "multi-candidate consensus."
        ),
        estimated_calls_min=3,
        estimated_calls_max=candidates,
        estimated_token_overhead_min=defn.estimated_token_overhead_min,
        estimated_token_overhead_max=defn.estimated_token_overhead_max,
    )


def evaluate_chain_of_verification(
    pir: PIR,
    features: TaskFeatures,
    config: RoutingConfig,
    defn: TechniqueDefinition,
) -> TechniqueApplicability:
    if (
        not features.model_verification_required
        and not any(
            o.mechanism in ("semantic", "external")
            for o in features.verification_obligations
        )
        and (
            features.verification_requirements.value != "yes"
            or bool(features.verification_obligations)
        )
        and features.evidence_requirements.value != "yes"
    ):
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.NOT_APPLICABLE,
            supporting_features=(),
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=("no_verifiable_claims_or_verification_criteria",),
            rule_rationale=("No verification obligation requires model checking."),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    if features.external_verification_required and features.unmet_required_capabilities:
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.BLOCKED_PREREQUISITE,
            supporting_features=features.evidence_requirements.evidence,
            matched_conditions=(),
            unmet_prerequisites=tuple(
                f"External retrieval capability required for: {cap}"
                for cap in features.unmet_required_capabilities
            ),
            exclusion_reasons=(
                "Cannot claim external evidence verification without retrieval capabilities",
            ),
            rule_rationale=(
                "External evidence verification is required, but necessary retrieval "
                "capabilities are absent from available_capabilities."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    mode = (
        "external_retrieval_verification"
        if features.external_verification_required
        else "internal_model_checking"
    )
    return TechniqueApplicability(
        technique_id=defn.id,
        status=ApplicabilityStatus.APPLICABLE,
        supporting_features=(
            *features.verification_requirements.evidence,
            *features.evidence_requirements.evidence,
        ),
        matched_conditions=(mode,),
        unmet_prerequisites=(),
        exclusion_reasons=(),
        rule_rationale=(
            f"Verification applicable via {mode}: checks explicit constraints, "
            "claims, or evidence criteria."
        ),
        estimated_calls_min=defn.estimated_calls_min,
        estimated_calls_max=defn.estimated_calls_max,
        estimated_token_overhead_min=defn.estimated_token_overhead_min,
        estimated_token_overhead_max=defn.estimated_token_overhead_max,
    )


def evaluate_self_refine(
    pir: PIR,
    features: TaskFeatures,
    config: RoutingConfig,
    defn: TechniqueDefinition,
) -> TechniqueApplicability:
    criteria: list[str] = []
    if features.verification_requirements.value == "yes":
        criteria.append("verification_criteria")
    if features.structured_output_requirements.value == "yes":
        criteria.append("structured_output_criteria")
    if features.mandatory_constraint_count >= 2:
        criteria.append(f"mandatory_constraints={features.mandatory_constraint_count}")
    if (
        features.creativity_requirements.value == "yes"
        and features.task_complexity != Complexity.SIMPLE
    ):
        criteria.append("non_simple_creative_quality")

    if not criteria:
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.NOT_APPLICABLE,
            supporting_features=(),
            matched_conditions=(),
            unmet_prerequisites=(),
            exclusion_reasons=("no_actionable_feedback_criteria",),
            rule_rationale=(
                "Task lacks explicit multi-constraint or quality feedback criteria to "
                "drive iterative self-refinement."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    if config.max_refinement_iterations < 1:
        return TechniqueApplicability(
            technique_id=defn.id,
            status=ApplicabilityStatus.BLOCKED_PREREQUISITE,
            supporting_features=tuple(criteria),
            matched_conditions=(),
            unmet_prerequisites=("max_refinement_iterations >= 1",),
            exclusion_reasons=(),
            rule_rationale=(
                "Actionable refinement criteria exist, but max_refinement_iterations=0."
            ),
            estimated_calls_min=0,
            estimated_calls_max=0,
            estimated_token_overhead_min=0,
            estimated_token_overhead_max=0,
        )

    return TechniqueApplicability(
        technique_id=defn.id,
        status=ApplicabilityStatus.APPLICABLE,
        supporting_features=tuple(criteria),
        matched_conditions=("actionable_feedback_and_bounded_iterations",),
        unmet_prerequisites=(),
        exclusion_reasons=(),
        rule_rationale=(
            "Actionable constraints or quality criteria enable bounded iterative "
            f"critique and refinement (up to {config.max_refinement_iterations} iterations; "
            "1 feedback + 1 refine call per iteration)."
        ),
        estimated_calls_min=2,
        estimated_calls_max=1 + 2 * config.max_refinement_iterations,
        estimated_token_overhead_min=defn.estimated_token_overhead_min,
        estimated_token_overhead_max=defn.estimated_token_overhead_max,
    )


APPLICABILITY_RULES: dict[TechniqueId, RuleFn] = {
    TechniqueId.DIRECT_PROMPTING: evaluate_direct_prompting,
    TechniqueId.META_PROMPTING: evaluate_meta_prompting,
    TechniqueId.DYNAMIC_FEW_SHOT: evaluate_dynamic_few_shot,
    TechniqueId.CONTRASTIVE_PROMPTING: evaluate_contrastive_prompting,
    TechniqueId.LEAST_TO_MOST: evaluate_least_to_most,
    TechniqueId.PLAN_AND_SOLVE: evaluate_plan_and_solve,
    TechniqueId.SELF_CONSISTENCY: evaluate_self_consistency,
    TechniqueId.CHAIN_OF_VERIFICATION: evaluate_chain_of_verification,
    TechniqueId.SELF_REFINE: evaluate_self_refine,
}


def evaluate_applicability(
    registry: TechniqueRegistry,
    pir: PIR,
    features: TaskFeatures,
    config: RoutingConfig,
) -> tuple[TechniqueApplicability, ...]:
    """Deterministically evaluate applicability for every registered technique."""
    results: list[TechniqueApplicability] = []
    for defn in registry.all():
        rule = APPLICABILITY_RULES[defn.id]
        results.append(rule(pir, features, config, defn))
    return tuple(results)
