import asyncio
from typing import Literal

from pydantic import Field

from ...pir import Contract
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
    execute_text_stage,
    finalize_result,
    wrap_untrusted,
)


class VerificationQuestionItem(Contract):
    id: str = Field(pattern=r"^[a-zA-Z0-9._-]+$")
    target_claim: str = Field(min_length=1)
    question: str = Field(min_length=1)


class VerificationPlan(Contract):
    questions: tuple[VerificationQuestionItem, ...] = Field(min_length=1)


class VerificationAnswer(Contract):
    question_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    basis: Literal["internal_model_checking", "supplied_context_check"]


class JointVerificationAnswers(Contract):
    answers: tuple[VerificationAnswer, ...] = Field(min_length=1)


class ClaimAssessment(Contract):
    claim: str = Field(min_length=1)
    status: Literal["verified", "contradicted", "uncertain", "unresolved"]
    note: str = Field(min_length=1)


class VerificationRevision(Contract):
    claim_assessments: tuple[ClaimAssessment, ...]
    revised_answer: str = Field(min_length=1)


async def run_chain_of_verification(
    tech_input: TechniqueInput, ctx: ExecutionContext
) -> TechniqueResult:
    """Factored or joint Chain-of-Verification with explicit external capability gating."""
    template = load_technique_template(TechniqueId.CHAIN_OF_VERIFICATION)
    pir = tech_input.pir
    features = extract_features(pir, tech_input.config.available_capabilities)

    # Milestone 3 implements no external retrieval tools; never fake external evidence!
    if features.external_verification_required:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=ExecutionStatus.UNSUPPORTED_CAPABILITY,
            stages=[],
            artifacts=[
                IntermediateArtifact(
                    artifact_type="capability_gate",
                    stage_id="cove_capability_gate",
                    data={
                        "external_verification_required": True,
                        "required_capabilities": list(features.required_capabilities),
                        "retrieval_implemented": False,
                    },
                )
            ],
            validation=ValidationResult(
                passed=False,
                failures=(
                    "External evidence verification is required, but no external retrieval capability is implemented",
                ),
            ),
            failure_reason="Unsupported capability: external retrieval is unavailable for mandatory evidence verification",
        )

    envelope = build_constraint_envelope(pir)
    supplied_ctx = build_supplied_context(tech_input)
    max_q = min(
        tech_input.config.max_verification_questions,
        ctx.budget.max_verification_questions,
    )
    stages: list[StageRecord] = []
    artifacts: list[IntermediateArtifact] = []

    # Stage 1: Initial draft
    draft_stage, draft_text = await execute_text_stage(
        ctx=ctx,
        stage_id="cove_initial_draft",
        name="Generate Initial Draft",
        messages=(
            PromptMessage(
                role="system",
                content=f"{template.stages['initial_draft']}\n\n{envelope}",
            ),
            PromptMessage(
                role="user",
                content=wrap_untrusted(
                    "cove_task_input",
                    {
                        "instruction": pir.original_instruction,
                        "supplied_context": supplied_ctx,
                    },
                ),
            ),
        ),
        temperature=tech_input.config.temperature,
    )
    stages.append(draft_stage)
    if draft_text is None:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=draft_stage.status,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False, failures=(draft_stage.error or "Initial draft failed",)
            ),
            failure_reason=draft_stage.error,
        )

    # Stage 2: Plan verification questions
    q_stage, v_plan = await execute_structured_stage(
        ctx=ctx,
        stage_id="cove_plan_verifications",
        name="Plan Verification Questions",
        messages=(
            PromptMessage(
                role="system",
                content=(
                    f"{template.stages['plan_verifications']}\n"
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
                        wrap_untrusted("initial_draft", draft_text),
                    ]
                ),
            ),
        ),
        model_cls=VerificationPlan,
        temperature=tech_input.config.temperature,
    )
    stages.append(q_stage)
    if v_plan is None:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=q_stage.status,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False,
                failures=(q_stage.error or "Verification planning failed",),
            ),
            failure_reason=q_stage.error,
        )

    questions = v_plan.questions[:max_q]
    artifacts.append(
        IntermediateArtifact(
            artifact_type="verification_questions",
            stage_id="cove_plan_verifications",
            data={
                "verification_mode": "internal_model_checking",
                "factored": tech_input.config.factored_verification,
                "questions": [q.model_dump(mode="json") for q in questions],
            },
        )
    )

    # Stage 3: Answer verification questions independently of initial_draft
    collected_answers: list[VerificationAnswer] = []
    if tech_input.config.factored_verification:

        async def _answer_single(
            q_item: VerificationQuestionItem,
        ) -> tuple[StageRecord, VerificationAnswer | None]:
            return await execute_structured_stage(
                ctx=ctx,
                stage_id=f"cove_answer_{q_item.id}",
                name=f"Factored Verification {q_item.id}",
                messages=(
                    PromptMessage(
                        role="system",
                        content=f"{template.stages['answer_verification_factored']}\n\n{envelope}",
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
                temperature=tech_input.config.temperature,
            )

        ans_results = await asyncio.gather(*(_answer_single(q) for q in questions))
        for st, ans in ans_results:
            stages.append(st)
            if ans is None:
                return finalize_result(
                    tech_input=tech_input,
                    template=template,
                    ctx=ctx,
                    status=st.status,
                    stages=stages,
                    artifacts=artifacts,
                    validation=ValidationResult(
                        passed=False,
                        failures=(st.error or f"Verification {st.stage_id} failed",),
                    ),
                    failure_reason=st.error,
                )
            collected_answers.append(ans)
    else:
        joint_stage, joint_ans = await execute_structured_stage(
            ctx=ctx,
            stage_id="cove_answer_joint",
            name="Joint Independent Verification",
            messages=(
                PromptMessage(
                    role="system",
                    content=f"{template.stages['answer_verifications_joint']}\n\n{envelope}",
                ),
                PromptMessage(
                    role="user",
                    content=wrap_untrusted(
                        "independent_verification_queries",
                        {
                            "questions": [q.model_dump(mode="json") for q in questions],
                            "original_instruction": pir.original_instruction,
                            "supplied_context": supplied_ctx,
                        },
                    ),
                ),
            ),
            model_cls=JointVerificationAnswers,
            temperature=tech_input.config.temperature,
        )
        stages.append(joint_stage)
        if joint_ans is None:
            return finalize_result(
                tech_input=tech_input,
                template=template,
                ctx=ctx,
                status=joint_stage.status,
                stages=stages,
                artifacts=artifacts,
                validation=ValidationResult(
                    passed=False,
                    failures=(joint_stage.error or "Joint verification failed",),
                ),
                failure_reason=joint_stage.error,
            )
        collected_answers.extend(joint_ans.answers)

    artifacts.append(
        IntermediateArtifact(
            artifact_type="verification_answers",
            stage_id="cove_answers",
            data={
                "verification_mode": "internal_model_checking",
                "answers": [a.model_dump(mode="json") for a in collected_answers],
            },
        )
    )

    # Stage 4: Compare draft vs verification answers and revise
    rev_stage, revision = await execute_structured_stage(
        ctx=ctx,
        stage_id="cove_compare_and_revise",
        name="Compare Draft and Produce Revised Answer",
        messages=(
            PromptMessage(
                role="system",
                content=f"{template.stages['compare_and_revise']}\n\n{envelope}",
            ),
            PromptMessage(
                role="user",
                content="\n\n".join(
                    [
                        wrap_untrusted("initial_draft", draft_text),
                        wrap_untrusted(
                            "verification_results",
                            [a.model_dump(mode="json") for a in collected_answers],
                        ),
                    ]
                ),
            ),
        ),
        model_cls=VerificationRevision,
        temperature=tech_input.config.temperature,
    )
    stages.append(rev_stage)
    if revision is None:
        return finalize_result(
            tech_input=tech_input,
            template=template,
            ctx=ctx,
            status=rev_stage.status,
            stages=stages,
            artifacts=artifacts,
            validation=ValidationResult(
                passed=False,
                failures=(rev_stage.error or "Verification revision failed",),
            ),
            failure_reason=rev_stage.error,
        )

    status_counts: dict[str, int] = {
        "verified": 0,
        "contradicted": 0,
        "uncertain": 0,
        "unresolved": 0,
    }
    for claim in revision.claim_assessments:
        status_counts[claim.status] += 1

    artifacts.append(
        IntermediateArtifact(
            artifact_type="verification_report",
            stage_id="cove_compare_and_revise",
            data={
                "verification_mode": "internal_model_checking",
                "counts": status_counts,
                "claims": [
                    c.model_dump(mode="json") for c in revision.claim_assessments
                ],
            },
        )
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
                "factored_independent_verification"
                if tech_input.config.factored_verification
                else "joint_independent_verification",
                "internal_model_checking_labeled",
            ),
        ),
        final_output=revision.revised_answer,
    )
