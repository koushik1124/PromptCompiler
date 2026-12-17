import json
import math
import random
import re
from typing import Any, Literal

from pydantic import Field

from ..compiler.runtime import RuntimeStatus
from ..compiler.service import ExecuteResponse
from ..engine.contracts import BudgetConsumption
from ..pir import Contract
from ..verification import VerificationDiagnostic
from .m5_dataset import HumanRubricCriterion, M5BenchmarkCase, ObjectiveRule

EvalMode = Literal["B0", "B1", "P1"]


class RuleCheckResult(Contract):
    rule_id: str
    category: Literal["correctness", "constraint"]
    rule_type: str
    passed: bool | None
    detail: str


class TechniqueEvidenceRecord(Contract):
    """Concise inspectable artifacts demonstrating active methodology behavior (no hidden CoT)."""

    selected_techniques: tuple[str, ...] = ()
    meta_prompt: dict[str, Any] | None = None
    few_shot: dict[str, Any] | None = None
    contrastive: dict[str, Any] | None = None
    least_to_most: dict[str, Any] | None = None
    plan_and_solve: dict[str, Any] | None = None
    self_consistency: dict[str, Any] | None = None
    chain_of_verification: dict[str, Any] | None = None
    self_refine: dict[str, Any] | None = None


class M5RunRecord(Contract):
    """Persisted raw result of executing one (case, mode) pair."""

    prompt_version: str | None = None
    prompt_sha256: str | None = None

    run_index: int
    case_id: str
    task_type: str
    mode: EvalMode
    model: str
    simulated: bool
    started_utc: str
    finished_utc: str
    latency_seconds: float
    execution_status: str
    provider_failed: bool = False
    rate_limited: bool = False
    budget_exhausted: bool = False
    failure_reason: str | None = None
    provider_error_category: str | None = None
    retry_after_seconds: float | None = None
    rate_limit_headers: dict[str, str] = Field(default_factory=dict)
    finish_reason: str | None = None
    pir_finish_reason: str | None = None
    truncated_stage: str | None = None
    last_successful_stage: str | None = None
    verification_diagnostics: tuple[VerificationDiagnostic, ...] = ()
    captured_pir_diagnostic_path: str | None = None
    locally_blocked_operations: int = 0
    selected_techniques: tuple[str, ...] = ()
    compiled_stages: tuple[str, ...] = ()
    questions: tuple[str, ...] = ()
    contradictions_detected: int = 0
    missing_inputs_detected: int = 0
    final_output: str | None = None
    usage: BudgetConsumption
    technique_evidence: TechniqueEvidenceRecord = TechniqueEvidenceRecord()


class M5CaseModeEvaluation(Contract):
    """Deterministic evaluation metrics for one (case, mode) record."""

    case_id: str
    mode: EvalMode
    end_to_end_completed: bool
    provider_failed: bool
    rate_limited: bool
    budget_exhausted: bool
    output_truncated: bool = False
    locally_blocked_operations: int = 0
    has_correctness_rules: bool
    has_constraint_rules: bool
    objective_correctness_passed: bool | None
    constraint_adherence_passed: bool | None
    rule_results: tuple[RuleCheckResult, ...] = ()
    expected_clarification: bool
    clarification_evaluated: bool = False
    clarification_triggered: bool
    clarification_accurate: bool | None
    unnecessary_clarification: bool
    contradiction_expected: bool
    contradiction_detected: bool | None
    missing_input_expected: bool
    missing_input_detected: bool | None
    logical_calls: int
    actual_provider_attempts: int
    reported_prompt_tokens: int | None
    reported_completion_tokens: int | None
    reported_total_tokens: int | None
    calls_missing_usage: int
    latency_seconds: float
    human_review_status: Literal["pending"] = "pending"


class ModeSummary(Contract):
    mode: EvalMode
    attempted_runs: int
    completed_runs: int
    provider_failures: int
    rate_limit_failures: int
    budget_exhausted_runs: int
    truncated_runs: int = 0
    locally_blocked_operations: int = 0
    end_to_end_success_rate: float | None
    correctness_applicable_completed: int
    objective_correctness_rate: float | None
    constraint_applicable_completed: int
    constraint_adherence_rate: float | None
    clarification_evaluated_runs: int
    clarification_accuracy: float | None
    unnecessary_clarifications: int
    total_logical_calls: int
    total_actual_provider_attempts: int
    total_reported_prompt_tokens: int | None
    total_reported_completion_tokens: int | None
    total_reported_tokens: int | None
    calls_missing_usage: int
    total_latency_seconds: float
    mean_latency_seconds: float | None


def _parse_json_dict(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_number_from_output(output: str, json_field: str | None) -> float | None:
    if json_field is not None:
        obj = _parse_json_dict(output)
        if obj is not None and json_field in obj:
            val = obj[json_field]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
        return None
    matches = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", output)
    if not matches:
        return None
    last = matches[-1].replace(",", "")
    try:
        return float(last)
    except ValueError:
        return None


def _evaluate_rule(rule: ObjectiveRule, output: str) -> RuleCheckResult:
    rt = rule.rule_type
    if rt == "json_object":
        obj = _parse_json_dict(output)
        ok = obj is not None
        return RuleCheckResult(
            rule_id=rule.rule_id,
            category=rule.category,
            rule_type=rt,
            passed=ok,
            detail="Valid JSON object." if ok else "Failed to parse raw JSON object.",
        )

    if rt == "required_json_keys":
        obj = _parse_json_dict(output)
        if obj is None:
            return RuleCheckResult(
                rule_id=rule.rule_id,
                category=rule.category,
                rule_type=rt,
                passed=False,
                detail="Cannot verify keys because output is not a JSON object.",
            )
        missing = [k for k in rule.required_keys if k not in obj]
        ok = not missing
        return RuleCheckResult(
            rule_id=rule.rule_id,
            category=rule.category,
            rule_type=rt,
            passed=ok,
            detail="All required keys present." if ok else f"Missing keys: {missing}",
        )

    if rt == "exact_json_fields":
        obj = _parse_json_dict(output)
        if obj is None:
            return RuleCheckResult(
                rule_id=rule.rule_id,
                category=rule.category,
                rule_type=rt,
                passed=False,
                detail="Cannot compare fields because output is not a JSON object.",
            )
        mismatches: list[str] = []
        for k, exp in rule.expected_fields.items():
            if k not in obj:
                mismatches.append(f"missing:{k}")
            else:
                got = obj[k]
                if isinstance(exp, (int, float)) and isinstance(got, (int, float)):
                    if not math.isclose(float(got), float(exp), abs_tol=1e-6):
                        mismatches.append(f"{k}:{got!r}!={exp!r}")
                elif str(got).strip().casefold() != str(exp).strip().casefold():
                    mismatches.append(f"{k}:{got!r}!={exp!r}")
        ok = not mismatches
        return RuleCheckResult(
            rule_id=rule.rule_id,
            category=rule.category,
            rule_type=rt,
            passed=ok,
            detail="All expected JSON fields match."
            if ok
            else f"Mismatches: {mismatches}",
        )

    if rt == "numeric_value":
        if rule.expected_number is None:
            return RuleCheckResult(
                rule_id=rule.rule_id,
                category=rule.category,
                rule_type=rt,
                passed=None,
                detail="No expected_number configured.",
            )
        extracted = _extract_number_from_output(output, rule.json_number_field)
        if extracted is None:
            return RuleCheckResult(
                rule_id=rule.rule_id,
                category=rule.category,
                rule_type=rt,
                passed=False,
                detail=f"No numeric value extracted (field={rule.json_number_field}).",
            )
        ok = math.isclose(
            extracted, rule.expected_number, abs_tol=rule.numeric_tolerance
        )
        return RuleCheckResult(
            rule_id=rule.rule_id,
            category=rule.category,
            rule_type=rt,
            passed=ok,
            detail=f"Extracted {extracted} vs expected {rule.expected_number} (±{rule.numeric_tolerance}).",
        )

    if rt == "exact_normalized":
        exp = " ".join((rule.expected_text or "").casefold().split())
        got = " ".join(output.casefold().split())
        ok = bool(exp) and got == exp
        return RuleCheckResult(
            rule_id=rule.rule_id,
            category=rule.category,
            rule_type=rt,
            passed=ok,
            detail="Normalized string matches."
            if ok
            else "Normalized string mismatch.",
        )

    if rt == "word_count_max":
        words = len(re.findall(r"\S+", output))
        cap = rule.max_words or 0
        ok = words <= cap
        return RuleCheckResult(
            rule_id=rule.rule_id,
            category=rule.category,
            rule_type=rt,
            passed=ok,
            detail=f"Word count {words} vs max {cap}.",
        )

    if rt == "exact_line_count":
        lines = [ln for ln in output.splitlines() if ln.strip()]
        target = rule.exact_count or 0
        ok = len(lines) == target
        return RuleCheckResult(
            rule_id=rule.rule_id,
            category=rule.category,
            rule_type=rt,
            passed=ok,
            detail=f"Nonblank line count {len(lines)} vs exact {target}.",
        )

    if rt == "exact_bullet_count":
        bullets = [ln for ln in output.splitlines() if re.match(r"^\s*[-*]\s+\S+", ln)]
        target = rule.exact_count or 0
        ok = len(bullets) == target
        return RuleCheckResult(
            rule_id=rule.rule_id,
            category=rule.category,
            rule_type=rt,
            passed=ok,
            detail=f"Bullet count {len(bullets)} vs exact {target}.",
        )

    if rt == "required_literal":
        lit = rule.literal_text or ""
        ok = lit.casefold() in output.casefold()
        return RuleCheckResult(
            rule_id=rule.rule_id,
            category=rule.category,
            rule_type=rt,
            passed=ok,
            detail=f"Required literal {lit!r} {'found' if ok else 'missing'}.",
        )

    if rt == "prohibited_literal":
        lit = rule.literal_text or ""
        found = lit.casefold() in output.casefold()
        ok = not found
        return RuleCheckResult(
            rule_id=rule.rule_id,
            category=rule.category,
            rule_type=rt,
            passed=ok,
            detail=f"Prohibited literal {lit!r} {'absent' if ok else 'FOUND'}.",
        )

    # markdown_table
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    has_pipe_row = any(ln.startswith("|") and ln.endswith("|") for ln in lines)
    has_sep = any(
        "|---" in ln.replace(" ", "") or "---|" in ln.replace(" ", "") for ln in lines
    )
    ok = has_pipe_row and has_sep
    return RuleCheckResult(
        rule_id=rule.rule_id,
        category=rule.category,
        rule_type=rt,
        passed=ok,
        detail="Markdown table structure detected."
        if ok
        else "Missing Markdown table header/separator.",
    )


def evaluate_m5_run(case: M5BenchmarkCase, rec: M5RunRecord) -> M5CaseModeEvaluation:
    """Deterministically evaluate a recorded M5 run without mixing failures into quality averages."""
    clarif_triggered = (
        rec.execution_status == RuntimeStatus.CLARIFICATION_REQUIRED.value
        or bool(rec.questions)
    )
    end_to_end_ok = (
        not rec.provider_failed
        and not rec.rate_limited
        and not rec.budget_exhausted
        and rec.execution_status
        in (
            RuntimeStatus.COMPLETED.value,
            RuntimeStatus.COMPLETED_WITH_LIMITATIONS.value,
            RuntimeStatus.CLARIFICATION_REQUIRED.value,
        )
    )

    has_corr = any(r.category == "correctness" for r in case.objective_rules)
    has_const = any(r.category == "constraint" for r in case.objective_rules)

    rule_results: list[RuleCheckResult] = []
    corr_passed: bool | None = None
    const_passed: bool | None = None

    if (
        end_to_end_ok
        and not case.expected_clarification
        and rec.final_output is not None
    ):
        for rule in case.objective_rules:
            rule_results.append(_evaluate_rule(rule, rec.final_output))
        corr_checks = [
            r
            for r in rule_results
            if r.category == "correctness" and r.passed is not None
        ]
        const_checks = [
            r
            for r in rule_results
            if r.category == "constraint" and r.passed is not None
        ]
        if corr_checks:
            corr_passed = all(bool(r.passed) for r in corr_checks)
        if const_checks:
            const_passed = all(bool(r.passed) for r in const_checks)

    clarif_acc: bool | None = None
    unnec_clarif = False
    contradiction_det: bool | None = None
    missing_det: bool | None = None

    output_truncated = rec.execution_status == RuntimeStatus.OUTPUT_TRUNCATED.value
    clarif_evaluated = end_to_end_ok

    if clarif_evaluated:
        clarif_acc = clarif_triggered == case.expected_clarification
        unnec_clarif = (not case.expected_clarification) and clarif_triggered
        if case.expected_contradiction:
            contradiction_det = rec.contradictions_detected > 0
        if case.expected_missing_input:
            missing_det = rec.missing_inputs_detected > 0 or clarif_triggered

    return M5CaseModeEvaluation(
        case_id=case.id,
        mode=rec.mode,
        end_to_end_completed=end_to_end_ok,
        provider_failed=rec.provider_failed,
        rate_limited=rec.rate_limited,
        budget_exhausted=rec.budget_exhausted,
        output_truncated=output_truncated,
        locally_blocked_operations=(
            rec.usage.locally_blocked_operations + rec.locally_blocked_operations
        ),
        has_correctness_rules=has_corr,
        has_constraint_rules=has_const,
        objective_correctness_passed=corr_passed,
        constraint_adherence_passed=const_passed,
        rule_results=tuple(rule_results),
        expected_clarification=case.expected_clarification,
        clarification_evaluated=clarif_evaluated,
        clarification_triggered=clarif_triggered,
        clarification_accurate=clarif_acc,
        unnecessary_clarification=unnec_clarif,
        contradiction_expected=case.expected_contradiction,
        contradiction_detected=contradiction_det,
        missing_input_expected=case.expected_missing_input,
        missing_input_detected=missing_det,
        logical_calls=rec.usage.logical_calls,
        actual_provider_attempts=rec.usage.actual_provider_attempts,
        reported_prompt_tokens=rec.usage.reported_prompt_tokens,
        reported_completion_tokens=rec.usage.reported_completion_tokens,
        reported_total_tokens=rec.usage.reported_total_tokens,
        calls_missing_usage=rec.usage.calls_missing_usage,
        latency_seconds=rec.latency_seconds,
    )


def summarize_mode_results(
    mode: EvalMode, evals: tuple[M5CaseModeEvaluation, ...]
) -> ModeSummary:
    """Aggregate mode metrics keeping end-to-end vs conditional quality denominators explicit."""
    rows = [e for e in evals if e.mode == mode]
    attempted = len(rows)
    completed = sum(1 for e in rows if e.end_to_end_completed)
    prov_fail = sum(1 for e in rows if e.provider_failed)
    rate_fail = sum(1 for e in rows if e.rate_limited)
    budg_fail = sum(1 for e in rows if e.budget_exhausted)

    corr_rows = [e for e in rows if e.objective_correctness_passed is not None]
    const_rows = [e for e in rows if e.constraint_adherence_passed is not None]
    clarif_rows = [e for e in rows if e.clarification_accurate is not None]

    prompt_vals = [
        e.reported_prompt_tokens for e in rows if e.reported_prompt_tokens is not None
    ]
    comp_vals = [
        e.reported_completion_tokens
        for e in rows
        if e.reported_completion_tokens is not None
    ]
    tot_vals = [
        e.reported_total_tokens for e in rows if e.reported_total_tokens is not None
    ]

    total_latency = sum(e.latency_seconds for e in rows)

    return ModeSummary(
        mode=mode,
        attempted_runs=attempted,
        completed_runs=completed,
        provider_failures=prov_fail,
        rate_limit_failures=rate_fail,
        budget_exhausted_runs=budg_fail,
        truncated_runs=sum(1 for e in rows if e.output_truncated),
        locally_blocked_operations=sum(e.locally_blocked_operations for e in rows),
        end_to_end_success_rate=(completed / attempted) if attempted else None,
        correctness_applicable_completed=len(corr_rows),
        objective_correctness_rate=(
            sum(1 for e in corr_rows if e.objective_correctness_passed) / len(corr_rows)
            if corr_rows
            else None
        ),
        constraint_applicable_completed=len(const_rows),
        constraint_adherence_rate=(
            sum(1 for e in const_rows if e.constraint_adherence_passed)
            / len(const_rows)
            if const_rows
            else None
        ),
        clarification_evaluated_runs=len(clarif_rows),
        clarification_accuracy=(
            sum(1 for e in clarif_rows if e.clarification_accurate) / len(clarif_rows)
            if clarif_rows
            else None
        ),
        unnecessary_clarifications=sum(1 for e in rows if e.unnecessary_clarification),
        total_logical_calls=sum(e.logical_calls for e in rows),
        total_actual_provider_attempts=sum(e.actual_provider_attempts for e in rows),
        total_reported_prompt_tokens=sum(prompt_vals) if prompt_vals else None,
        total_reported_completion_tokens=sum(comp_vals) if comp_vals else None,
        total_reported_tokens=sum(tot_vals) if tot_vals else None,
        calls_missing_usage=sum(e.calls_missing_usage for e in rows),
        total_latency_seconds=round(total_latency, 4),
        mean_latency_seconds=round(total_latency / attempted, 4) if attempted else None,
    )


def extract_technique_evidence(resp: ExecuteResponse) -> TechniqueEvidenceRecord:
    """Extract concise inspectable technique evidence from ExecuteResponse artifacts."""
    selected = (
        tuple(t.value for t in resp.strategy_plan.selected_techniques)
        if resp.strategy_plan is not None
        else ()
    )
    by_type: dict[str, dict[str, Any]] = {}
    for art in resp.trace.artifacts:
        # Preserve earliest or latest as needed; store structured copy cleanly
        if art.artifact_type == "verification_questions":
            by_type["verification_questions"] = art.data
        elif art.artifact_type == "verification_answers":
            by_type["verification_answers"] = art.data
        else:
            by_type[art.artifact_type] = art.data

    cove_data: dict[str, Any] | None = None
    if any(
        k in by_type
        for k in (
            "verification_questions",
            "verification_answers",
            "verification_report",
        )
    ):
        cove_data = {
            "questions": by_type.get("verification_questions", {}).get("questions", []),
            "independent_answers": by_type.get("verification_answers", {}).get(
                "answers", []
            ),
            "claim_assessments": by_type.get("verification_report", {}).get(
                "claims", []
            ),
            "revised_output": resp.final_output,
        }

    sc_data = by_type.get("self_consistency_vote")
    if sc_data is not None and resp.compiled_plan is not None:
        shared_disclosure = [
            lim
            for lim in resp.compiled_plan.optimization_report.semantic_limitations
            if "shared" in lim.lower() or "candidate" in lim.lower()
        ]
        sc_data = {
            **sc_data,
            "temperature": resp.compiled_plan.generation_options.temperature,
            "top_p": resp.compiled_plan.generation_options.top_p,
            "shared_plan_disclosure": shared_disclosure,
        }

    sr_data = by_type.get("refinement_history")
    if sr_data is not None:
        sr_data = {
            **sr_data,
            "final_output": resp.final_output,
            "deterministic_validation_after": (
                resp.validation_report.model_dump(mode="json")
                if resp.validation_report is not None
                else None
            ),
        }

    return TechniqueEvidenceRecord(
        selected_techniques=selected,
        meta_prompt=by_type.get("meta_prompt"),
        few_shot=by_type.get("selected_examples"),
        contrastive=by_type.get("contrastive_pairs"),
        least_to_most=by_type.get("subproblem_solutions")
        or by_type.get("decomposition_plan"),
        plan_and_solve=by_type.get("execution_plan"),
        self_consistency=sc_data,
        chain_of_verification=cove_data,
        self_refine=sr_data,
    )


class BlindCandidateEntry(Contract):
    label: Literal["Candidate A", "Candidate B", "Candidate C"]
    execution_status: str
    output_text: str | None
    questions: tuple[str, ...] = ()


class BlindCaseItem(Contract):
    case_id: str
    task_type: str
    original_instruction: str
    supplied_context: tuple[str, ...] = ()
    rubric_criteria: tuple[HumanRubricCriterion, ...]
    candidates: tuple[BlindCandidateEntry, ...]
    review_status: Literal["pending"] = "pending"
    preferred_label: (
        Literal[
            "Candidate A",
            "Candidate B",
            "Candidate C",
            "tie",
            "insufficient_evidence",
            "uncertain",
        ]
        | None
    ) = None
    scores_by_label: dict[str, dict[str, int | None]] = Field(default_factory=dict)
    reviewer_rationale: str | None = None


class BlindComparisonPackage(Contract):
    package_version: Literal["1.0"] = "1.0"
    experiment_id: str
    seed: int
    cases: tuple[BlindCaseItem, ...]


class BlindMappingPackage(Contract):
    package_version: Literal["1.0"] = "1.0"
    experiment_id: str
    seed: int
    mappings: dict[str, dict[str, EvalMode]]


def build_blind_review_artifacts(
    *,
    experiment_id: str,
    seed: int,
    cases: tuple[M5BenchmarkCase, ...],
    runs: tuple[M5RunRecord, ...],
) -> tuple[BlindComparisonPackage, BlindMappingPackage]:
    """Generate anonymized seeded A/B/C comparison sheets plus separate unblinding key."""
    rng = random.Random(seed)
    labels: list[Literal["Candidate A", "Candidate B", "Candidate C"]] = [
        "Candidate A",
        "Candidate B",
        "Candidate C",
    ]
    by_case_mode: dict[tuple[str, EvalMode], M5RunRecord] = {
        (r.case_id, r.mode): r for r in runs
    }

    blind_cases: list[BlindCaseItem] = []
    mappings: dict[str, dict[str, EvalMode]] = {}

    ordered_modes: tuple[EvalMode, ...] = ("B0", "B1", "P1")
    for case in cases:
        available_modes: list[EvalMode] = [
            m for m in ordered_modes if (case.id, m) in by_case_mode
        ]
        if not available_modes:
            continue
        shuffled_modes = list(available_modes)
        rng.shuffle(shuffled_modes)

        case_map: dict[str, EvalMode] = {}
        cand_entries: list[BlindCandidateEntry] = []
        scores_placeholder: dict[str, dict[str, int | None]] = {}

        for lbl, mode in zip(
            labels[: len(shuffled_modes)], shuffled_modes, strict=True
        ):
            rec = by_case_mode[(case.id, mode)]
            case_map[lbl] = mode
            cand_entries.append(
                BlindCandidateEntry(
                    label=lbl,
                    execution_status=rec.execution_status,
                    output_text=rec.final_output,
                    questions=rec.questions,
                )
            )
            scores_placeholder[lbl] = {
                crit.criterion_name: None for crit in case.human_review_criteria
            }

        mappings[case.id] = case_map
        blind_cases.append(
            BlindCaseItem(
                case_id=case.id,
                task_type=case.task_type,
                original_instruction=case.original_instruction,
                supplied_context=case.supplied_context,
                rubric_criteria=case.human_review_criteria,
                candidates=tuple(cand_entries),
                scores_by_label=scores_placeholder,
            )
        )

    return (
        BlindComparisonPackage(
            experiment_id=experiment_id,
            seed=seed,
            cases=tuple(blind_cases),
        ),
        BlindMappingPackage(
            experiment_id=experiment_id,
            seed=seed,
            mappings=mappings,
        ),
    )
