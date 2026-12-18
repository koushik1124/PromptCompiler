import re

from ...pir import PIR
from ...routing.registry import TechniqueId
from ..context import ExecutionContext, estimate_tokens
from ..contracts import (
    ExampleEntry,
    ExecutionStatus,
    IntermediateArtifact,
    PromptMessage,
    StageRecord,
    TechniqueInput,
    TechniqueResult,
    ValidationResult,
)
from ..templates import load_example_library, load_technique_template
from .base import (
    build_constraint_envelope,
    build_supplied_context,
    execute_text_stage,
    final_answer_options,
    finalize_result,
    norm_text,
    wants_structured_json,
    wrap_untrusted,
)


def _infer_output_format(pir: PIR) -> str:
    joined = " ".join(
        r.text.casefold() for r in (*pir.output_requirements, *pir.explicit_constraints)
    )
    if "json" in joined:
        return "json"
    if "markdown" in joined or "table" in joined:
        return "markdown"
    if pir.task_category.value == "software_engineering":
        return "code"
    return "prose"


def _parse_pir_supplied_examples(pir: PIR) -> list[ExampleEntry]:
    parsed: list[ExampleEntry] = []
    for idx, ctx_text in enumerate(pir.available_context):
        if "->" in ctx_text and (
            "example" in ctx_text.casefold() or "sample" in ctx_text.casefold()
        ):
            left, right = ctx_text.split("->", 1)
            cleaned_in = re.sub(
                r"^(example|sample)\s*:\s*", "", left.strip(), flags=re.IGNORECASE
            )
            cleaned_out = right.strip()
            if cleaned_in and cleaned_out:
                parsed.append(
                    ExampleEntry(
                        id=f"user-ctx-{idx + 1}",
                        task_category=pir.task_category.value,
                        output_format=_infer_output_format(pir),
                        input_text=cleaned_in,
                        output_text=cleaned_out,
                        provenance="user_supplied:pir.available_context",
                    )
                )
    return parsed


def select_relevant_examples(
    tech_input: TechniqueInput,
) -> tuple[list[dict[str, object]], list[str]]:
    """Deterministically rank compatible examples within top_k and example_token_budget."""
    pir = tech_input.pir
    target_format = _infer_output_format(pir)
    query_tokens = set(norm_text(pir.original_instruction).split())

    candidates: list[tuple[ExampleEntry, int]] = []
    for ex in tech_input.supplied_examples:
        candidates.append((ex, 1))
    for ex in _parse_pir_supplied_examples(pir):
        candidates.append((ex, 1))
    if tech_input.config.include_curated_library:
        library = load_example_library()
        for ex in library.examples:
            candidates.append((ex, 0))

    scored: list[tuple[float, int, str, ExampleEntry, str]] = []
    for ex, source_prio in candidates:
        cat_match = (
            ex.task_category == pir.task_category.value
            or pir.task_category.value == "unknown"
        )
        fmt_match = ex.output_format == target_format
        if not cat_match and not fmt_match:
            continue
        ex_tokens = set(norm_text(ex.input_text).split())
        union = query_tokens | ex_tokens
        jaccard = len(query_tokens & ex_tokens) / len(union) if union else 0.0
        bonus = (0.5 if fmt_match else 0.0) + (0.25 if cat_match else 0.0)
        score = round(jaccard + bonus, 6)
        rationale = (
            f"format_match={fmt_match}, category_match={cat_match}, "
            f"lexical_jaccard={jaccard:.3f}, source_priority={source_prio}"
        )
        scored.append((score, source_prio, ex.id, ex, rationale))

    # Stable deterministic ranking: highest score, user-supplied before curated, ascending id
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))

    selected: list[dict[str, object]] = []
    reasons: list[str] = []
    tokens_used = 0
    for score, _, _, ex, rationale in scored:
        if len(selected) >= tech_input.config.top_k_examples:
            break
        cost = estimate_tokens(ex.input_text) + estimate_tokens(ex.output_text)
        if tokens_used + cost > tech_input.config.example_token_budget:
            continue
        tokens_used += cost
        selected.append(
            {
                "id": ex.id,
                "task_category": ex.task_category,
                "output_format": ex.output_format,
                "input_text": ex.input_text,
                "output_text": ex.output_text,
                "provenance": ex.provenance,
                "score": score,
                "estimated_tokens": cost,
                "rationale": rationale,
            }
        )
        reasons.append(f"{ex.id} ({ex.provenance}): {rationale}")

    return selected, reasons


async def run_dynamic_few_shot(
    tech_input: TechniqueInput, ctx: ExecutionContext
) -> TechniqueResult:
    """Select compatible examples deterministically, record provenance, and execute."""
    template = load_technique_template(TechniqueId.DYNAMIC_FEW_SHOT)
    pir = tech_input.pir
    selected, rationale = select_relevant_examples(tech_input)

    if not selected:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=ExecutionStatus.UNMET_PREREQUISITE,
            stages=[],
            artifacts=[
                IntermediateArtifact(
                    artifact_type="few_shot_selection",
                    stage_id="select_examples",
                    data={"selected_examples": [], "rationale": []},
                )
            ],
            validation=ValidationResult(
                passed=False,
                failures=("No compatible user-supplied or curated examples found",),
            ),
            failure_reason="Unmet prerequisite: no compatible demonstration examples available",
        )

    artifacts = [
        IntermediateArtifact(
            artifact_type="few_shot_selection",
            stage_id="select_examples",
            data={"selected_examples": selected, "rationale": rationale},
        )
    ]

    envelope = build_constraint_envelope(pir)
    system_parts = [template.stages["execute"], envelope]
    if wants_structured_json(pir):
        system_parts.append("Output Requirement: Respond with valid JSON only.")

    user_content = "\n\n".join(
        [
            wrap_untrusted(
                "selected_demonstrations",
                [
                    {
                        "id": s["id"],
                        "provenance": s["provenance"],
                        "input": s["input_text"],
                        "output": s["output_text"],
                    }
                    for s in selected
                ],
            ),
            wrap_untrusted(
                "target_task",
                {
                    "instruction": pir.original_instruction,
                    "supplied_context": build_supplied_context(tech_input),
                },
            ),
        ]
    )
    messages = (
        PromptMessage(role="system", content="\n\n".join(system_parts)),
        PromptMessage(role="user", content=user_content),
    )
    stage, output = await execute_text_stage(
        ctx=ctx,
        options=final_answer_options(pir),
        stage_id="few_shot_execute",
        name="Execute With Selected Examples",
        messages=messages,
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
            checks=("compatible_examples_selected", "provenance_recorded"),
        ),
        final_output=output,
        failure_reason=stage.error,
    )
