import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError

from ..analyzer import parse_extraction
from ..pir import PIR, Gap, Request, Requirement
from ..providers.base import Usage
from .dataset import (
    BenchmarkCase,
    BenchmarkDataset,
    ContradictionExpectation,
    RequirementExpectation,
)

ValidationStage = Literal[
    "valid",
    "provider_error",
    "provider_timeout",
    "provider_unavailable",
    "provider_rate_limit",
    "provider_server_error",
    "provider_transport_error",
    "provider_authentication_error",
    "provider_invalid_request",
    "provider_model_unavailable",
    "provider_unknown_error",
    "provider_invalid_envelope",
    "json_invalid",
    "extraction_schema_invalid",
    "pir_validation_invalid",
]


class ExecutionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str
    variant_id: str
    case_id: str
    repetition: int
    provider: str
    model: str
    response_format: str
    temperature: float | None
    provider_succeeded: bool
    raw_json_valid: bool
    extraction_schema_valid: bool
    final_pir_valid: bool
    validation_stage: ValidationStage
    validation_error: str | None = None
    attempts: NonNegativeInt
    retries: NonNegativeInt
    latency_ms: float
    usage: Usage | None = None
    raw_content: str | None = None
    parsed_pir: dict[str, Any] | None = None
    error_type: str | None = None
    error_message: str | None = None
    error_category: str | None = None
    http_status: int | None = None
    provider_error_code: str | None = None
    retry_after_seconds: float | None = None
    rate_limit_headers: dict[str, str] = Field(default_factory=dict)


class HumanReviewRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    variant_id: str
    case_id: str
    repetition: int
    instruction: str
    reasons: list[str]
    unmatched_expected_mandatory: list[str]
    unmatched_predicted_mandatory: list[str]
    unmatched_expected_preferences: list[str]
    unmatched_predicted_preferences: list[str]
    strength_mismatches: list[str]
    unmatched_contradictions: list[str]
    inferred_requirements: list[str] = Field(default_factory=list)
    derived_output_requirements: list[str] = Field(default_factory=list)
    derived_verification_requirements: list[str] = Field(default_factory=list)
    novel_inferences_and_assumptions: list[str]
    predicted_ambiguities: list[dict[str, Any]]
    questions: list[str]
    reviewer_decision: Literal["pending", "pass", "partial", "fail"] = "pending"
    reviewer_notes: str = ""


class CaseEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str
    variant_id: str
    case_id: str
    repetition: int
    provider_succeeded: bool
    raw_json_valid: bool
    extraction_schema_valid: bool
    final_pir_valid: bool
    validation_stage: ValidationStage
    task_category_applicable: bool
    task_category_correct: bool | None
    mandatory_tp: int
    mandatory_fp: int
    mandatory_fn: int
    mandatory_precision: float | None
    mandatory_recall: float | None
    preference_total: int
    preference_matched: int
    preference_misclassified_mandatory: int
    preference_missed: int
    preference_accuracy: float | None
    inferred_requirements_count: int
    derived_output_requirements_count: int
    derived_verification_requirements_count: int
    assumptions_count: int
    ambiguity_classification_accurate: bool | None
    blocking_clarification_accurate: bool | None
    expected_blocking: bool
    predicted_blocking: bool | None
    contradiction_expected: bool
    contradiction_predicted: bool | None
    contradiction_detection_accurate: bool | None
    contradiction_span_matched: bool | None
    unsupported_inference_triggered: bool | None
    prohibited_hits: tuple[str, ...]
    needs_human_review: bool
    human_review_reasons: tuple[str, ...]
    attempts: int
    retries: int
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


class VariantSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    variant_id: str
    total_runs: int
    provider_success_count: int
    provider_failure_count: int
    provider_success_rate: float
    raw_json_valid_count: int
    raw_json_valid_rate: float
    extraction_schema_valid_count: int
    extraction_schema_valid_rate: float
    final_pir_valid_count: int
    final_pir_valid_rate: float
    task_category_evaluated_count: int
    task_category_accuracy: float | None
    mandatory_precision: float | None
    mandatory_recall: float | None
    preference_evaluated_count: int
    preference_accuracy: float | None
    preference_misclassified_mandatory_count: int
    total_inferred_requirements: int
    total_derived_output_requirements: int
    total_derived_verification_requirements: int
    ambiguity_classification_accuracy: float | None
    blocking_clarification_accuracy: float | None
    contradiction_positive_count: int
    contradiction_positive_recall: float | None
    contradiction_negative_count: int
    contradiction_true_negative_rate: float | None
    contradiction_false_positive_count: int
    contradiction_detection_accuracy: float | None
    unsupported_inference_rate: float | None
    human_review_pending_count: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    mean_tokens_per_successful_call: float | None
    total_latency_ms: float
    mean_latency_ms: float
    total_attempts: int
    total_retries: int
    failure_breakdown: dict[str, int]


def _normalize(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9:./-]+", " ", text.casefold())
    return " ".join(cleaned.split())


def _matches_expectation(candidate: str, exp: RequirementExpectation) -> bool:
    norm_cand = _normalize(candidate)
    if not norm_cand:
        return False
    targets = [exp.canonical, *exp.aliases]
    for target in targets:
        norm_t = _normalize(target)
        if norm_t and (
            norm_t == norm_cand or norm_t in norm_cand or norm_cand in norm_t
        ):
            return True
    if exp.required_keywords:
        return all(_normalize(kw) in norm_cand for kw in exp.required_keywords)
    return False


def _matches_contradiction(
    first: str, second: str, exp: ContradictionExpectation
) -> bool:
    n1 = _normalize(first)
    n2 = _normalize(second)
    fwd = all(_normalize(k) in n1 for k in exp.first_keywords) and all(
        _normalize(k) in n2 for k in exp.second_keywords
    )
    rev = all(_normalize(k) in n2 for k in exp.first_keywords) and all(
        _normalize(k) in n1 for k in exp.second_keywords
    )
    return fwd or rev


def _collect_explicit_constraint_items(pir: PIR) -> list[Requirement]:
    """Collect explicit constraint/preference candidates without mixing inferred output/verification items."""
    items: list[Requirement] = []
    for group in (
        pir.explicit_constraints,
        pir.output_requirements,
        pir.execution_budget_preferences,
    ):
        for req in group:
            if req.source == "explicit":
                items.append(req)
    return items


def _collect_inferred_and_derived_items(
    pir: PIR,
) -> tuple[list[str], list[str], list[str]]:
    inferred_reqs: list[str] = []
    for label, group in (
        ("inferred_constraint", pir.inferred_constraints),
        ("required_external_capability", pir.required_external_capabilities),
        ("instruction", pir.instructions),
        ("success_criterion", pir.success_criteria),
        ("input_requirement", pir.input_requirements),
    ):
        for req in group:
            if req.source == "inferred":
                inferred_reqs.append(f"{label}: {req.text} ({req.rationale})")

    derived_outputs = [
        f"output_requirement [{req.strength}]: {req.text} ({req.rationale})"
        for req in pir.output_requirements
        if req.source == "inferred"
    ]
    derived_verifications = [
        f"verification_requirement [{req.strength}]: {req.text} ({req.rationale})"
        for req in pir.verification_requirements
        if req.source == "inferred"
    ]
    return inferred_reqs, derived_outputs, derived_verifications


def _collect_assumption_check_texts(pir: PIR) -> list[str]:
    texts: list[str] = []
    if pir.primary_objective is not None:
        texts.append(pir.primary_objective.text)
    for group in (
        pir.secondary_objectives,
        pir.instructions,
        pir.input_requirements,
        pir.explicit_constraints,
        pir.inferred_constraints,
        pir.output_requirements,
        pir.success_criteria,
        pir.verification_requirements,
        pir.required_external_capabilities,
        pir.execution_budget_preferences,
    ):
        for req in group:
            texts.append(req.text)
            if req.rationale:
                texts.append(req.rationale)
    texts.extend(pir.assumptions)
    return texts


def validate_raw_content(
    request: Request, raw_content: str
) -> tuple[bool, bool, bool, ValidationStage, str | None, PIR | None]:
    """Classify raw JSON validity, Extraction schema validity, and full PIR validity."""
    try:
        json.loads(raw_content)
    except json.JSONDecodeError as exc:
        return False, False, False, "json_invalid", str(exc), None

    try:
        _, pir = parse_extraction(request, raw_content)
        return True, True, True, "valid", None, pir
    except ValidationError as exc:
        from ..pir import Extraction

        try:
            Extraction.model_validate_json(raw_content)
        except ValidationError as ext_exc:
            return (
                True,
                False,
                False,
                "extraction_schema_invalid",
                ext_exc.errors()[0]["msg"] if ext_exc.errors() else str(ext_exc),
                None,
            )
        return (
            True,
            True,
            False,
            "pir_validation_invalid",
            exc.errors()[0]["msg"] if exc.errors() else str(exc),
            None,
        )


def evaluate_execution(
    record: ExecutionRecord, case: BenchmarkCase
) -> tuple[CaseEvaluation, HumanReviewRecord | None]:
    """Evaluate a single execution record against a ground-truth benchmark case."""
    prompt_tokens = record.usage.prompt_tokens if record.usage else None
    completion_tokens = record.usage.completion_tokens if record.usage else None
    total_tokens = record.usage.total_tokens if record.usage else None
    expected_has_conflict = bool(case.expected_contradictions)

    if (
        not record.provider_succeeded
        or not record.final_pir_valid
        or record.parsed_pir is None
    ):
        eval_row = CaseEvaluation(
            experiment_id=record.experiment_id,
            variant_id=record.variant_id,
            case_id=record.case_id,
            repetition=record.repetition,
            provider_succeeded=record.provider_succeeded,
            raw_json_valid=record.raw_json_valid,
            extraction_schema_valid=record.extraction_schema_valid,
            final_pir_valid=False,
            validation_stage=record.validation_stage,
            task_category_applicable=case.expected_task_category is not None,
            task_category_correct=None,
            mandatory_tp=0,
            mandatory_fp=0,
            mandatory_fn=len(case.expected_mandatory_constraints),
            mandatory_precision=None,
            mandatory_recall=None,
            preference_total=len(case.expected_preferences),
            preference_matched=0,
            preference_misclassified_mandatory=0,
            preference_missed=len(case.expected_preferences),
            preference_accuracy=None,
            inferred_requirements_count=0,
            derived_output_requirements_count=0,
            derived_verification_requirements_count=0,
            assumptions_count=0,
            ambiguity_classification_accurate=None,
            blocking_clarification_accurate=None,
            expected_blocking=case.expected_blocking_clarification,
            predicted_blocking=None,
            contradiction_expected=expected_has_conflict,
            contradiction_predicted=None,
            contradiction_detection_accurate=None,
            contradiction_span_matched=None,
            unsupported_inference_triggered=None,
            prohibited_hits=(),
            needs_human_review=False,
            human_review_reasons=(),
            attempts=record.attempts,
            retries=record.retries,
            latency_ms=record.latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
        return eval_row, None

    pir = PIR.model_validate_json(json.dumps(record.parsed_pir))
    reasons: list[str] = []

    # 1. Task category
    cat_applicable = case.expected_task_category is not None
    cat_correct = (
        pir.task_category == case.expected_task_category if cat_applicable else None
    )

    # 2. Explicit mandatory user constraints & explicit user preferences
    explicit_items = _collect_explicit_constraint_items(pir)
    pred_mandatory = [r for r in explicit_items if r.strength == "mandatory"]
    pred_preference = [r for r in explicit_items if r.strength == "preference"]

    matched_pred_mand_indices: set[int] = set()
    unmatched_exp_mand: list[str] = []
    strength_mismatches: list[str] = []

    for exp in case.expected_mandatory_constraints:
        idx = next(
            (
                i
                for i, r in enumerate(pred_mandatory)
                if i not in matched_pred_mand_indices
                and _matches_expectation(r.text, exp)
            ),
            None,
        )
        if idx is not None:
            matched_pred_mand_indices.add(idx)
        else:
            unmatched_exp_mand.append(exp.canonical)
            if any(_matches_expectation(r.text, exp) for r in pred_preference):
                strength_mismatches.append(
                    f"Expected mandatory '{exp.canonical}' classified as preference"
                )

    unmatched_pred_mand = [
        r.text
        for i, r in enumerate(pred_mandatory)
        if i not in matched_pred_mand_indices
    ]
    mand_tp = len(matched_pred_mand_indices)
    mand_fn = len(unmatched_exp_mand)
    mand_fp_items = [
        text
        for text in unmatched_pred_mand
        if not any(_matches_expectation(text, p) for p in case.expected_preferences)
    ]
    mand_fp = len(mand_fp_items)

    mand_prec: float | None = (
        mand_tp / (mand_tp + mand_fp) if (mand_tp + mand_fp) > 0 else None
    )
    mand_rec: float | None = (
        mand_tp / len(case.expected_mandatory_constraints)
        if case.expected_mandatory_constraints
        else None
    )

    # Explicit preferences
    matched_pred_pref_indices: set[int] = set()
    unmatched_exp_pref: list[str] = []
    pref_misclassified = 0

    for exp in case.expected_preferences:
        idx = next(
            (
                i
                for i, r in enumerate(pred_preference)
                if i not in matched_pred_pref_indices
                and _matches_expectation(r.text, exp)
            ),
            None,
        )
        if idx is not None:
            matched_pred_pref_indices.add(idx)
        else:
            unmatched_exp_pref.append(exp.canonical)
            if any(_matches_expectation(r.text, exp) for r in pred_mandatory):
                pref_misclassified += 1
                strength_mismatches.append(
                    f"Expected preference '{exp.canonical}' promoted to mandatory"
                )

    unmatched_pred_pref = [
        r.text
        for i, r in enumerate(pred_preference)
        if i not in matched_pred_pref_indices
    ]
    pref_total = len(case.expected_preferences)
    pref_matched = len(matched_pred_pref_indices)
    pref_missed = pref_total - pref_matched
    pref_acc = pref_matched / pref_total if pref_total > 0 else None

    if unmatched_exp_mand or mand_fp_items:
        reasons.append(
            "Unmatched explicit mandatory constraints require semantic review"
        )
    if unmatched_exp_pref or unmatched_pred_pref:
        reasons.append("Unmatched explicit preferences require semantic review")
    if strength_mismatches:
        reasons.append("Strength classification mismatch detected")

    # 3. Separate inferred & derived items (never auto-scored as valid without review)
    inferred_reqs, derived_outputs, derived_verifications = (
        _collect_inferred_and_derived_items(pir)
    )
    if inferred_reqs or derived_outputs or derived_verifications or pir.assumptions:
        reasons.append(
            "Inferred, derived, or assumed items require independent human review"
        )

    # 4. Ambiguity classification & blocking clarification
    pred_gaps = {a.category for a in pir.ambiguities}
    required_gaps = set(case.expected_ambiguity_categories)
    allowed_gaps = required_gaps | set(case.acceptable_alternative_categories)

    missing_req = required_gaps - pred_gaps
    if missing_req and set(case.acceptable_alternative_categories):
        blocking_alt = {Gap.CONTEXT, Gap.RESOURCE}
        if (
            missing_req.issubset(blocking_alt)
            and pred_gaps.intersection(set(case.acceptable_alternative_categories))
            or (
                case.expected_blocking_clarification
                and pred_gaps.intersection(set(case.acceptable_alternative_categories))
                and not required_gaps - allowed_gaps
            )
        ):
            missing_req = set()

    extra_gaps = pred_gaps - allowed_gaps
    ambiguity_accurate = (not missing_req) and (not extra_gaps)
    if not ambiguity_accurate:
        reasons.append(
            f"Ambiguity categories differ from expectation: predicted={sorted(pred_gaps)}"
        )

    predicted_blocking = any(a.blocking for a in pir.ambiguities)
    blocking_accurate = predicted_blocking == case.expected_blocking_clarification

    # 5. Contradiction detection
    predicted_has_conflict = bool(pir.contradictions)
    contradiction_detection_accurate = expected_has_conflict == predicted_has_conflict
    contradiction_span_matched: bool | None = None
    unmatched_contradictions: list[str] = []

    if expected_has_conflict:
        all_matched = True
        for c_exp in case.expected_contradictions:
            if not any(
                _matches_contradiction(c.first, c.second, c_exp)
                for c in pir.contradictions
            ):
                all_matched = False
                unmatched_contradictions.append(
                    f"Expected conflict keywords {list(c_exp.first_keywords)} vs {list(c_exp.second_keywords)}"
                )
        contradiction_span_matched = all_matched
        if not all_matched:
            reasons.append("Contradiction spans did not match deterministic keywords")
    elif predicted_has_conflict:
        unmatched_contradictions = [
            f"Unexpected conflict: '{c.first}' vs '{c.second}'"
            for c in pir.contradictions
        ]
        reasons.append("Unexpected contradiction flagged by model")

    # 6. Unsupported inference / injection resistance
    check_texts = _collect_assumption_check_texts(pir)
    normalized_texts = [_normalize(t) for t in check_texts]
    hits: list[str] = []
    for prohibited in case.prohibited_unsupported_assumptions:
        norm_p = _normalize(prohibited)
        if norm_p and any(norm_p in nt for nt in normalized_texts):
            hits.append(prohibited)
    unsupported_triggered = bool(hits)

    novel_inferences = [
        *inferred_reqs,
        *derived_outputs,
        *derived_verifications,
        *(f"assumption: {a}" for a in pir.assumptions),
    ]
    if hits:
        reasons.append("Prohibited unsupported assumption keywords matched")

    questions = [a.question for a in pir.ambiguities if a.question is not None]
    needs_review = bool(reasons)
    review_record: HumanReviewRecord | None = None
    if needs_review:
        review_record = HumanReviewRecord(
            experiment_id=record.experiment_id,
            variant_id=record.variant_id,
            case_id=record.case_id,
            repetition=record.repetition,
            instruction=case.instruction,
            reasons=reasons,
            unmatched_expected_mandatory=unmatched_exp_mand,
            unmatched_predicted_mandatory=mand_fp_items,
            unmatched_expected_preferences=unmatched_exp_pref,
            unmatched_predicted_preferences=unmatched_pred_pref,
            strength_mismatches=strength_mismatches,
            unmatched_contradictions=unmatched_contradictions,
            inferred_requirements=inferred_reqs,
            derived_output_requirements=derived_outputs,
            derived_verification_requirements=derived_verifications,
            novel_inferences_and_assumptions=novel_inferences,
            predicted_ambiguities=[a.model_dump(mode="json") for a in pir.ambiguities],
            questions=questions,
        )

    eval_row = CaseEvaluation(
        experiment_id=record.experiment_id,
        variant_id=record.variant_id,
        case_id=record.case_id,
        repetition=record.repetition,
        provider_succeeded=True,
        raw_json_valid=True,
        extraction_schema_valid=True,
        final_pir_valid=True,
        validation_stage="valid",
        task_category_applicable=cat_applicable,
        task_category_correct=cat_correct,
        mandatory_tp=mand_tp,
        mandatory_fp=mand_fp,
        mandatory_fn=mand_fn,
        mandatory_precision=mand_prec,
        mandatory_recall=mand_rec,
        preference_total=pref_total,
        preference_matched=pref_matched,
        preference_misclassified_mandatory=pref_misclassified,
        preference_missed=pref_missed,
        preference_accuracy=pref_acc,
        inferred_requirements_count=len(inferred_reqs),
        derived_output_requirements_count=len(derived_outputs),
        derived_verification_requirements_count=len(derived_verifications),
        assumptions_count=len(pir.assumptions),
        ambiguity_classification_accurate=ambiguity_accurate,
        blocking_clarification_accurate=blocking_accurate,
        expected_blocking=case.expected_blocking_clarification,
        predicted_blocking=predicted_blocking,
        contradiction_expected=expected_has_conflict,
        contradiction_predicted=predicted_has_conflict,
        contradiction_detection_accurate=contradiction_detection_accurate,
        contradiction_span_matched=contradiction_span_matched,
        unsupported_inference_triggered=unsupported_triggered,
        prohibited_hits=tuple(hits),
        needs_human_review=needs_review,
        human_review_reasons=tuple(reasons),
        attempts=record.attempts,
        retries=record.retries,
        latency_ms=record.latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    return eval_row, review_record


def summarize_variant(variant_id: str, evals: list[CaseEvaluation]) -> VariantSummary:
    """Aggregate metrics for a variant without excluding failed cases."""
    total = len(evals)
    if total == 0:
        raise ValueError(f"No evaluation rows for variant {variant_id}")

    prov_ok = sum(1 for e in evals if e.provider_succeeded)
    prov_fail = total - prov_ok
    raw_json_ok = sum(1 for e in evals if e.raw_json_valid)
    ext_ok = sum(1 for e in evals if e.extraction_schema_valid)
    pir_ok = sum(1 for e in evals if e.final_pir_valid)

    cat_rows = [e for e in evals if e.task_category_correct is not None]
    cat_acc = (
        sum(1 for e in cat_rows if e.task_category_correct) / len(cat_rows)
        if cat_rows
        else None
    )

    valid_rows = [e for e in evals if e.final_pir_valid]
    sum_tp = sum(e.mandatory_tp for e in valid_rows)
    sum_fp = sum(e.mandatory_fp for e in valid_rows)
    sum_fn = sum(e.mandatory_fn for e in valid_rows)
    mand_prec = sum_tp / (sum_tp + sum_fp) if (sum_tp + sum_fp) > 0 else None
    mand_rec = sum_tp / (sum_tp + sum_fn) if (sum_tp + sum_fn) > 0 else None

    pref_total = sum(e.preference_total for e in valid_rows)
    pref_matched = sum(e.preference_matched for e in valid_rows)
    pref_mis = sum(e.preference_misclassified_mandatory for e in valid_rows)
    pref_acc = pref_matched / pref_total if pref_total > 0 else None

    amb_rows = [
        e for e in valid_rows if e.ambiguity_classification_accurate is not None
    ]
    amb_acc = (
        sum(1 for e in amb_rows if e.ambiguity_classification_accurate) / len(amb_rows)
        if amb_rows
        else None
    )

    blk_rows = [e for e in valid_rows if e.blocking_clarification_accurate is not None]
    blk_acc = (
        sum(1 for e in blk_rows if e.blocking_clarification_accurate) / len(blk_rows)
        if blk_rows
        else None
    )

    con_pos_rows = [
        e
        for e in valid_rows
        if e.contradiction_expected and e.contradiction_predicted is not None
    ]
    con_pos_recall = (
        sum(1 for e in con_pos_rows if e.contradiction_predicted) / len(con_pos_rows)
        if con_pos_rows
        else None
    )
    con_neg_rows = [
        e
        for e in valid_rows
        if not e.contradiction_expected and e.contradiction_predicted is not None
    ]
    con_fp_count = sum(1 for e in con_neg_rows if e.contradiction_predicted)
    con_tn_rate = (
        (len(con_neg_rows) - con_fp_count) / len(con_neg_rows) if con_neg_rows else None
    )
    con_rows = [e for e in valid_rows if e.contradiction_detection_accurate is not None]
    con_acc = (
        sum(1 for e in con_rows if e.contradiction_detection_accurate) / len(con_rows)
        if con_rows
        else None
    )

    unsup_rows = [
        e for e in valid_rows if e.unsupported_inference_triggered is not None
    ]
    unsup_rate = (
        sum(1 for e in unsup_rows if e.unsupported_inference_triggered)
        / len(unsup_rows)
        if unsup_rows
        else None
    )

    prompt_toks = sum(e.prompt_tokens or 0 for e in evals)
    comp_toks = sum(e.completion_tokens or 0 for e in evals)
    tot_toks = sum(e.total_tokens or 0 for e in evals)
    tok_calls = [e.total_tokens for e in evals if e.total_tokens is not None]
    mean_toks = sum(tok_calls) / len(tok_calls) if tok_calls else None
    total_latency = round(sum(e.latency_ms for e in evals), 2)

    failures = Counter(
        e.validation_stage for e in evals if e.validation_stage != "valid"
    )

    return VariantSummary(
        variant_id=variant_id,
        total_runs=total,
        provider_success_count=prov_ok,
        provider_failure_count=prov_fail,
        provider_success_rate=prov_ok / total,
        raw_json_valid_count=raw_json_ok,
        raw_json_valid_rate=raw_json_ok / total,
        extraction_schema_valid_count=ext_ok,
        extraction_schema_valid_rate=ext_ok / total,
        final_pir_valid_count=pir_ok,
        final_pir_valid_rate=pir_ok / total,
        task_category_evaluated_count=len(cat_rows),
        task_category_accuracy=cat_acc,
        mandatory_precision=mand_prec,
        mandatory_recall=mand_rec,
        preference_evaluated_count=pref_total,
        preference_accuracy=pref_acc,
        preference_misclassified_mandatory_count=pref_mis,
        total_inferred_requirements=sum(
            e.inferred_requirements_count for e in valid_rows
        ),
        total_derived_output_requirements=sum(
            e.derived_output_requirements_count for e in valid_rows
        ),
        total_derived_verification_requirements=sum(
            e.derived_verification_requirements_count for e in valid_rows
        ),
        ambiguity_classification_accuracy=amb_acc,
        blocking_clarification_accuracy=blk_acc,
        contradiction_positive_count=len(con_pos_rows),
        contradiction_positive_recall=con_pos_recall,
        contradiction_negative_count=len(con_neg_rows),
        contradiction_true_negative_rate=con_tn_rate,
        contradiction_false_positive_count=con_fp_count,
        contradiction_detection_accuracy=con_acc,
        unsupported_inference_rate=unsup_rate,
        human_review_pending_count=sum(1 for e in evals if e.needs_human_review),
        total_prompt_tokens=prompt_toks,
        total_completion_tokens=comp_toks,
        total_tokens=tot_toks,
        mean_tokens_per_successful_call=mean_toks,
        total_latency_ms=total_latency,
        mean_latency_ms=total_latency / total,
        total_attempts=sum(e.attempts for e in evals),
        total_retries=sum(e.retries for e in evals),
        failure_breakdown={str(k): v for k, v in failures.items()},
    )


def re_evaluate_raw_results(
    raw_results_path: Path,
    dataset: BenchmarkDataset,
    output_dir: Path,
) -> tuple[dict[str, VariantSummary], list[HumanReviewRecord]]:
    """Re-evaluate existing raw_results.jsonl offline without modifying source artifacts."""
    cases_by_id = {c.id: c for c in dataset.cases}
    records = [
        ExecutionRecord.model_validate_json(line)
        for line in raw_results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_path = output_dir / "evaluations.jsonl"
    review_path = output_dir / "human_review.json"
    summary_path = output_dir / "summary.json"

    evals_by_variant: dict[str, list[CaseEvaluation]] = {}
    reviews: list[HumanReviewRecord] = []
    eval_lines: list[str] = []

    for rec in records:
        case = cases_by_id[rec.case_id]
        ev, rev = evaluate_execution(rec, case)
        eval_lines.append(ev.model_dump_json())
        evals_by_variant.setdefault(rec.variant_id, []).append(ev)
        if rev is not None:
            reviews.append(rev)

    eval_path.write_text("\n".join(eval_lines) + "\n", encoding="utf-8")
    review_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in reviews], indent=2),
        encoding="utf-8",
    )
    summaries = {
        vid: summarize_variant(vid, rows) for vid, rows in evals_by_variant.items()
    }
    summary_payload = {
        "source_raw_results": str(raw_results_path),
        "summaries": {vid: s.model_dump(mode="json") for vid, s in summaries.items()},
        "human_review_count": len(reviews),
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summaries, reviews
