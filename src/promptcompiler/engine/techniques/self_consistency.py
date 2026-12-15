import asyncio
import json
import re
from collections import Counter

from pydantic import Field

from ...pir import Contract
from ...providers.base import GenerationOptions
from ...routing.features import extract_features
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
    finalize_result,
    norm_text,
    wants_structured_json,
    wrap_untrusted,
)


class CandidateAnswer(Contract):
    reasoning_summary: str = Field(min_length=1)
    final_answer: str = Field(min_length=1)


def normalize_comparable_answer(raw_answer: str, *, expect_json: bool = False) -> str:
    """Task-specific deterministic answer normalization for majority voting."""
    stripped = raw_answer.strip()
    if expect_json:
        try:
            obj = json.loads(stripped)
            return json.dumps(obj, sort_keys=True, ensure_ascii=False)
        except json.JSONDecodeError:
            pass

    # Numeric canonicalization (e.g., "42.00" -> "42", "1,200" -> "1200")
    numeric_candidate = stripped.replace(",", "")
    if re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)", numeric_candidate):
        val = float(numeric_candidate)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"

    return norm_text(stripped)


async def run_self_consistency(
    tech_input: TechniqueInput, ctx: ExecutionContext
) -> TechniqueResult:
    """Generate independent candidates, normalize comparable answers, and vote deterministically."""
    template = load_technique_template(TechniqueId.SELF_CONSISTENCY)
    pir = tech_input.pir
    features = extract_features(pir, tech_input.config.available_capabilities)

    if (
        features.creativity_requirements.value == "yes"
        or features.objective_answer_comparability.value == "no"
    ) and not tech_input.config.allow_creative_self_consistency:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=ExecutionStatus.UNMET_PREREQUISITE,
            stages=[],
            artifacts=[],
            validation=ValidationResult(
                passed=False,
                failures=(
                    "Self-Consistency is excluded for open-ended creative or non-comparable tasks",
                ),
            ),
            failure_reason="Unmet prerequisite: answer domain is not objectively comparable",
        )

    target_candidates = min(
        tech_input.config.candidate_count, ctx.budget.max_candidate_generations
    )
    if target_candidates < 3:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=ExecutionStatus.UNMET_PREREQUISITE,
            stages=[],
            artifacts=[],
            validation=ValidationResult(
                passed=False,
                failures=("Self-Consistency requires at least 3 candidates",),
            ),
            failure_reason=f"Unmet prerequisite: candidate count ({target_candidates}) < 3",
        )

    envelope = build_constraint_envelope(pir)
    supplied_ctx = build_supplied_context(tech_input)
    is_json = wants_structured_json(pir)
    sampling_temp = (
        tech_input.config.temperature
        if tech_input.config.temperature is not None
        else 0.7
    )
    sc_options = GenerationOptions(
        temperature=sampling_temp,
        top_p=tech_input.config.top_p,
        max_output_tokens=tech_input.config.max_output_tokens,
    )

    base_messages = (
        PromptMessage(
            role="system",
            content=f"{template.stages['generate_candidate']}\n\n{envelope}",
        ),
        PromptMessage(
            role="user",
            content=wrap_untrusted(
                "independent_candidate_task",
                {
                    "instruction": pir.original_instruction,
                    "supplied_context": supplied_ctx,
                },
            ),
        ),
    )

    async def _run_candidate(idx: int) -> tuple[StageRecord, CandidateAnswer | None]:
        return await execute_structured_stage(
            ctx=ctx,
            stage_id=f"sc_candidate_{idx}",
            name=f"Independent Candidate {idx}",
            messages=base_messages,
            model_cls=CandidateAnswer,
            temperature=sampling_temp,
            options=sc_options,
        )

    results = await asyncio.gather(
        *(_run_candidate(i) for i in range(1, target_candidates + 1))
    )
    stages: list[StageRecord] = [s for s, _ in results]
    valid_candidates: list[tuple[int, CandidateAnswer, str]] = []
    for idx, (_, cand) in enumerate(results, start=1):
        if cand is not None:
            normed = normalize_comparable_answer(cand.final_answer, expect_json=is_json)
            valid_candidates.append((idx, cand, normed))

    artifacts: list[IntermediateArtifact] = [
        IntermediateArtifact(
            artifact_type="sampling_settings",
            stage_id="sc_config",
            data={
                "requested_candidates": target_candidates,
                "temperature_requested": sampling_temp,
                "cross_candidate_visibility": False,
            },
        )
    ]

    if len(valid_candidates) < 2:
        failure_statuses = [
            s.status for s in stages if s.status != ExecutionStatus.SUCCEEDED
        ]
        err_status = (
            failure_statuses[0]
            if failure_statuses
            else ExecutionStatus.VALIDATION_FAILED
        )
        artifacts.append(
            IntermediateArtifact(
                artifact_type="self_consistency_vote",
                stage_id="sc_vote",
                data={
                    "valid_candidates": len(valid_candidates),
                    "agreement_distribution": {},
                    "insufficient_candidates": True,
                },
            )
        )
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=err_status,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False,
                checks=("checked_minimum_valid_candidates",),
                failures=(
                    f"Only {len(valid_candidates)} valid candidates obtained (need >= 2)",
                ),
            ),
            failure_reason=f"Insufficient valid candidates ({len(valid_candidates)}) for consensus voting",
        )

    counts = Counter(normed for _, _, normed in valid_candidates)
    top_count = max(counts.values())
    tied_leaders = sorted(ans for ans, cnt in counts.items() if cnt == top_count)
    is_tie = len(tied_leaders) > 1

    # Deterministic winner selection: highest vote count, earliest candidate on tie
    winner_norm = next(
        normed for _, _, normed in valid_candidates if normed in tied_leaders
    )
    winner_raw = next(
        cand.final_answer
        for _, cand, normed in valid_candidates
        if normed == winner_norm
    )

    artifacts.append(
        IntermediateArtifact(
            artifact_type="candidate_answers",
            stage_id="sc_candidates",
            data={
                "candidates": [
                    {
                        "candidate_index": idx,
                        "final_answer": cand.final_answer,
                        "normalized_answer": normed,
                        "reasoning_summary": cand.reasoning_summary,
                    }
                    for idx, cand, normed in valid_candidates
                ]
            },
        )
    )
    artifacts.append(
        IntermediateArtifact(
            artifact_type="self_consistency_vote",
            stage_id="sc_vote",
            data={
                "valid_candidates": len(valid_candidates),
                "agreement_distribution": dict(counts),
                "winner_normalized": winner_norm,
                "winner_votes": top_count,
                "is_tie": is_tie,
                "tied_answers": tied_leaders if is_tie else [],
                "tie_resolution": "earliest_candidate_deterministic"
                if is_tie
                else "strict_majority",
            },
        )
    )

    termination_reason = (
        f"Tie detected across {tied_leaders} ({top_count} votes each); selected earliest tied candidate deterministically"
        if is_tie
        else f"Consensus reached ({top_count}/{len(valid_candidates)} candidates agreed)"
    )

    return finalize_result(
        tech_input=tech_input,
        template=template,
        ctx=ctx,
        status=ExecutionStatus.SUCCEEDED,
        stages=stages,
        artifacts=artifacts,
        validation=ValidationResult(
            passed=True,
            checks=(
                "independent_candidates_generated",
                "task_specific_answer_normalization",
                "majority_vote_with_tie_detection",
            ),
        ),
        final_output=winner_raw,
        termination_reason=termination_reason,
    )
