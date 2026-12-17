import json
import math
import re
from typing import Literal

from ..pir import PIR, Contract
from ..verification import (
    classify,
    extract_prohibited_literal,
    output_contract,
    prohibited_literal_violated,
)

CheckStatus = Literal[
    "passed",
    "failed",
    "not_applicable",
    "not_verifiable_deterministically",
]


class OutputCheckResult(Contract):
    check_name: str
    status: CheckStatus
    detail: str
    constraint_ref: str | None = None


class FinalOutputValidationReport(Contract):
    overall_passed: bool
    deterministic_failures: tuple[str, ...]
    unverifiable_semantically: tuple[str, ...]
    checks: tuple[OutputCheckResult, ...]


_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _extract_word_limit(text: str) -> int | None:
    m = re.search(
        r"(?:under|at most|no more than|max(?:imum)?|<=)\s+(\d+)\s+words?",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return int(m.group(1))
    return None


def _extract_line_or_bullet_limit(text: str) -> tuple[str, int] | None:
    m_line = re.search(
        r"exactly\s+(\d+|one|two|three|four|five|six)\s+lines?",
        text,
        flags=re.IGNORECASE,
    )
    if m_line:
        raw = m_line.group(1).casefold()
        n = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
        return "lines", n
    m_bul = re.search(
        r"(\d+|one|two|three|four|five|six)\s+bullets?", text, flags=re.IGNORECASE
    )
    if m_bul:
        raw = m_bul.group(1).casefold()
        n = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
        return "bullets", n
    return None


def _reject_constant(value: str) -> None:
    raise ValueError("Non-finite JSON number")


def _finite_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return result


def validate_final_output(
    pir: PIR, final_output: str | None
) -> FinalOutputValidationReport:
    """Run deterministic output checks and classify semantic checks as non-verifiable."""
    if final_output is None or not final_output.strip():
        return FinalOutputValidationReport(
            overall_passed=False,
            deterministic_failures=("Final output is empty or missing",),
            unverifiable_semantically=(),
            checks=(
                OutputCheckResult(
                    check_name="non_empty_output",
                    status="failed",
                    detail="No final output was produced.",
                ),
            ),
        )

    checks: list[OutputCheckResult] = []
    failures: list[str] = []
    unverifiable: list[str] = []

    constraint_texts = [
        *(r.text for r in pir.explicit_constraints),
        *(r.text for r in pir.output_requirements),
    ]
    joined = " ".join(constraint_texts).casefold()

    def check(name: str, passed: bool, description: str) -> None:
        if not passed:
            failures.append(description)
        checks.append(
            OutputCheckResult(
                check_name=name,
                status="passed" if passed else "failed",
                detail=description if not passed else f"{name} satisfied",
            )
        )

    contract = output_contract(pir)
    parsed: object = None
    if contract.requires_json:
        try:
            parsed = json.loads(
                final_output,
                parse_constant=_reject_constant,
                parse_float=_finite_number,
                object_pairs_hook=_unique_object,
            )
        except (ValueError, RecursionError):
            check(
                "json_syntax",
                False,
                "Expected strict JSON with unique keys and finite numbers.",
            )
        else:
            check("json_syntax", True, "")
        if contract.object_required:
            check(
                "json_object",
                isinstance(parsed, dict),
                "Expected a top-level JSON object.",
            )
        if contract.array_required:
            check(
                "json_array",
                isinstance(parsed, list),
                "Expected a top-level JSON array.",
            )
        items = (
            parsed if contract.array_required and isinstance(parsed, list) else [parsed]
        )
        for item in items:
            obj = item if isinstance(item, dict) else {}
            if contract.keys:
                missing = [k for k in contract.keys if k not in obj]
                check(
                    "required_fields",
                    not missing,
                    f"Missing required fields: {missing}",
                )
            if contract.exact_keys:
                check(
                    "exact_keys",
                    set(obj) == set(contract.keys),
                    "Expected exactly the requested JSON keys.",
                )
            for key in contract.numbers:
                check(
                    "numeric_type",
                    type(obj.get(key)) in (int, float),
                    f"Expected a JSON number for {key}.",
                )
    else:
        checks.append(
            OutputCheckResult(
                check_name="json_syntax",
                status="not_applicable",
                detail="No JSON output requested.",
            )
        )
    if contract.forbid_fences:
        check(
            "no_markdown_fences",
            not re.search(r"`{3}|~{3}", final_output),
            "Markdown fences are prohibited.",
        )
    for problem in contract.unresolved:
        check("unresolved_contract", False, problem)
    obligations = [
        classify(req, contract, pir) for req in pir.verification_requirements
    ]
    for obligation in obligations:
        if obligation.requirement.strength != "mandatory":
            continue
        if obligation.mechanism == "source_grounding" and obligation.field:
            field_value = (
                parsed.get(obligation.field) if isinstance(parsed, dict) else None
            )
            check(
                "verbatim_context",
                isinstance(field_value, str)
                and bool(field_value.strip())
                and any(field_value in c for c in pir.available_context),
                "Field must occur verbatim in supplied context.",
            )
        if obligation.mechanism == "unknown":
            check(
                "unresolved_verification",
                False,
                "Unsupported mandatory verification obligation.",
            )

    # 2. Word count bounds
    word_limits = [
        (txt, lim)
        for txt in constraint_texts
        if (lim := _extract_word_limit(txt)) is not None
    ]
    if word_limits:
        actual_words = len(final_output.split())
        for ref_txt, lim in word_limits:
            is_strict_under = "under " in ref_txt.casefold()
            ok = actual_words < lim if is_strict_under else actual_words <= lim
            if ok:
                checks.append(
                    OutputCheckResult(
                        check_name="word_count_bounds",
                        status="passed",
                        detail=f"Word count {actual_words} satisfies '{ref_txt}'.",
                        constraint_ref=ref_txt,
                    )
                )
            else:
                msg = f"Word count {actual_words} violates '{ref_txt}'."
                failures.append(msg)
                checks.append(
                    OutputCheckResult(
                        check_name="word_count_bounds",
                        status="failed",
                        detail=msg,
                        constraint_ref=ref_txt,
                    )
                )
    else:
        checks.append(
            OutputCheckResult(
                check_name="word_count_bounds",
                status="not_applicable",
                detail="No explicit word count limits specified.",
            )
        )

    # 3. Line / bullet count bounds
    count_specs = [
        (txt, spec)
        for txt in constraint_texts
        if (spec := _extract_line_or_bullet_limit(txt)) is not None
    ]
    if count_specs:
        for ref_txt, (kind, n) in count_specs:
            if kind == "lines":
                actual = len([ln for ln in final_output.splitlines() if ln.strip()])
            else:
                actual = len(
                    [
                        ln
                        for ln in final_output.splitlines()
                        if ln.lstrip().startswith(("- ", "* "))
                    ]
                )
            if actual == n:
                checks.append(
                    OutputCheckResult(
                        check_name=f"{kind}_count",
                        status="passed",
                        detail=f"Observed {actual} {kind} matching '{ref_txt}'.",
                        constraint_ref=ref_txt,
                    )
                )
            else:
                msg = f"Observed {actual} {kind}, expected {n} ('{ref_txt}')."
                failures.append(msg)
                checks.append(
                    OutputCheckResult(
                        check_name=f"{kind}_count",
                        status="failed",
                        detail=msg,
                        constraint_ref=ref_txt,
                    )
                )
    else:
        checks.append(
            OutputCheckResult(
                check_name="structure_counts",
                status="not_applicable",
                detail="No explicit line or bullet count specified.",
            )
        )

    # 4. Prohibited literal content (shared with verification.py contract)
    prohibited_targets: list[tuple[str, str]] = []
    seen_phrases: set[str] = set()
    for req in pir.explicit_constraints:
        if req.strength != "mandatory":
            continue
        lit = extract_prohibited_literal(req.text)
        if (
            lit
            and lit in contract.prohibited_literals
            and lit.casefold() not in seen_phrases
        ):
            seen_phrases.add(lit.casefold())
            prohibited_targets.append((lit, req.text))
    for lit in contract.prohibited_literals:
        if lit.casefold() not in seen_phrases:
            seen_phrases.add(lit.casefold())
            prohibited_targets.append((lit, lit))
    for obligation in obligations:
        if (
            obligation.requirement.strength == "mandatory"
            and obligation.check == "prohibited_literal_content"
            and obligation.prohibited_content
            and obligation.prohibited_content.casefold() not in seen_phrases
        ):
            seen_phrases.add(obligation.prohibited_content.casefold())
            prohibited_targets.append(
                (obligation.prohibited_content, obligation.requirement.text)
            )

    prohibited_checked = False
    for phrase, ref_text in prohibited_targets:
        if prohibited_literal_violated(phrase, final_output):
            prohibited_checked = True
            msg = f"Output appears to violate exclusion constraint '{ref_text}'."
            failures.append(msg)
            checks.append(
                OutputCheckResult(
                    check_name="prohibited_literal_content",
                    status="failed",
                    detail=msg,
                    constraint_ref=ref_text,
                )
            )
        elif phrase:
            prohibited_checked = True
            checks.append(
                OutputCheckResult(
                    check_name="prohibited_literal_content",
                    status="passed",
                    detail=f"No literal violation detected for '{ref_text}'.",
                    constraint_ref=ref_text,
                )
            )
    if not prohibited_checked:
        checks.append(
            OutputCheckResult(
                check_name="prohibited_literal_content",
                status="not_applicable",
                detail="No literal exclusion clauses matched deterministic pattern.",
            )
        )

    # 5. Output structure (Markdown table / numeric format)
    if "markdown" in joined and "table" in joined:
        has_table = "|" in final_output and "---" in final_output
        if has_table:
            checks.append(
                OutputCheckResult(
                    check_name="output_structure",
                    status="passed",
                    detail="Markdown table delimiter syntax detected.",
                )
            )
        else:
            msg = "Expected Markdown table syntax ('|' and '---')."
            failures.append(msg)
            checks.append(
                OutputCheckResult(
                    check_name="output_structure", status="failed", detail=msg
                )
            )
    else:
        checks.append(
            OutputCheckResult(
                check_name="output_structure",
                status="not_applicable",
                detail="No Markdown table structure requested.",
            )
        )

    # 6. Semantic requirements are NEVER falsely certified as deterministically verified
    # Only remove criteria that the structural checks above actually cover.
    semantic_items = [
        r.text
        for r in (*pir.explicit_constraints, *pir.success_criteria)
        if classify(r, contract, pir).mechanism != "structural"
    ]
    semantic_items.extend(
        o.requirement.text
        for o in obligations
        if o.mechanism not in ("structural", "source_grounding")
    )
    if semantic_items:
        unverifiable.extend(semantic_items)
        checks.append(
            OutputCheckResult(
                check_name="semantic_requirements",
                status="not_verifiable_deterministically",
                detail=(
                    f"{len(semantic_items)} semantic/quality requirements cannot be "
                    "proven solely by deterministic string or syntax validators."
                ),
            )
        )
    else:
        checks.append(
            OutputCheckResult(
                check_name="semantic_requirements",
                status="not_applicable",
                detail="No additional semantic criteria listed.",
            )
        )

    return FinalOutputValidationReport(
        overall_passed=not failures,
        deterministic_failures=tuple(failures),
        unverifiable_semantically=tuple(unverifiable),
        checks=tuple(checks),
    )
