from ...pir import PIR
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
from ..templates import (
    ContrastivePairEntry,
    load_contrastive_library,
    load_technique_template,
)
from .base import (
    build_constraint_envelope,
    build_supplied_context,
    execute_text_stage,
    final_answer_options,
    finalize_result,
    wants_structured_json,
    wrap_untrusted,
)


def _construct_rule_derived_pairs(pir: PIR) -> list[ContrastivePairEntry]:
    pairs: list[ContrastivePairEntry] = []
    neg_markers = (
        "without",
        "never",
        "excluding",
        "must not",
        "do not",
        "avoid",
        "only",
    )
    for idx, req in enumerate(pir.explicit_constraints):
        lower = req.text.casefold()
        if any(m in lower for m in neg_markers):
            pairs.append(
                ContrastivePairEntry(
                    id=f"constructed-rule-{idx + 1}",
                    task_category=pir.task_category.value,
                    boundary_type="pir_constraint_boundary",
                    positive_example=f"Strictly satisfies: '{req.text}'.",
                    negative_example=f"Violates or ignores constraint: '{req.text}'.",
                    difference_explanation=(
                        f"Constructed contrast enforcing mandatory rule '{req.text}'."
                    ),
                    provenance="constructed_from_pir_constraints",
                    is_constructed=True,
                )
            )
    return pairs


def select_contrastive_pairs(tech_input: TechniqueInput) -> list[ContrastivePairEntry]:
    pir = tech_input.pir
    selected: list[ContrastivePairEntry] = _construct_rule_derived_pairs(pir)

    if tech_input.config.include_curated_library:
        library = load_contrastive_library()
        is_json = wants_structured_json(pir)
        for pair in library.pairs:
            if (
                pair.boundary_type == "strict_json_output"
                and is_json
                or (
                    pair.task_category == pir.task_category.value
                    and pir.explicit_constraints
                )
            ):
                selected.append(pair)

    return selected[: tech_input.config.top_k_examples + 1]


async def run_contrastive_prompting(
    tech_input: TechniqueInput, ctx: ExecutionContext
) -> TechniqueResult:
    """Construct or select acceptable vs. unacceptable pairs and execute with negative boundaries."""
    template = load_technique_template(TechniqueId.CONTRASTIVE_PROMPTING)
    pir = tech_input.pir
    pairs = select_contrastive_pairs(tech_input)

    if not pairs:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=ExecutionStatus.UNMET_PREREQUISITE,
            stages=[],
            artifacts=[
                IntermediateArtifact(
                    artifact_type="contrastive_pairs",
                    stage_id="select_contrastive_pairs",
                    data={"pairs": []},
                )
            ],
            validation=ValidationResult(
                passed=False,
                failures=(
                    "No strict negative constraints or format boundaries justify contrastive pairs",
                ),
            ),
            failure_reason="Unmet prerequisite: no meaningful valid-vs-invalid contrast applies",
        )

    serialized_pairs = [p.model_dump(mode="json") for p in pairs]
    artifacts = [
        IntermediateArtifact(
            artifact_type="contrastive_pairs",
            stage_id="select_contrastive_pairs",
            data={"pairs": serialized_pairs},
        )
    ]

    envelope = build_constraint_envelope(pir)
    system_parts = [template.stages["execute"], envelope]
    if wants_structured_json(pir):
        system_parts.append("Output Requirement: Respond with valid JSON only.")

    formatted_contrasts = [
        {
            "id": p.id,
            "provenance": p.provenance,
            "is_constructed": p.is_constructed,
            "ACCEPTABLE": p.positive_example,
            "UNACCEPTABLE OUTPUT TO AVOID": p.negative_example,
            "why_different": p.difference_explanation,
        }
        for p in pairs
    ]
    user_content = "\n\n".join(
        [
            wrap_untrusted("contrastive_pairs", formatted_contrasts),
            wrap_untrusted(
                "target_task",
                {
                    "instruction": pir.original_instruction,
                    "supplied_context": build_supplied_context(tech_input),
                },
            ),
        ]
    )
    stage, output = await execute_text_stage(
        ctx=ctx,
        options=final_answer_options(pir),
        stage_id="contrastive_execute",
        name="Execute With Contrastive Pairs",
        messages=(
            PromptMessage(role="system", content="\n\n".join(system_parts)),
            PromptMessage(role="user", content=user_content),
        ),
        temperature=tech_input.config.temperature,
    )
    stages: list[StageRecord] = [stage]

    return finalize_result(
        tech_input=tech_input,
        template=template,
        ctx=ctx,
        status=stage.status,
        stages=stages,
        artifacts=artifacts,
        validation=ValidationResult(
            passed=output is not None,
            checks=(
                "contrastive_pairs_recorded",
                "negative_examples_explicitly_labeled",
            ),
        ),
        final_output=output,
        failure_reason=stage.error,
    )
