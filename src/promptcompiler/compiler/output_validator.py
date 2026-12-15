import json
import re
from typing import Literal

from ..pir import PIR, Contract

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


def _extract_expected_json_fields(pir: PIR) -> tuple[str, ...]:
    candidates = re.findall(
        r"\b([a-z][a-z0-9]*_[a-z0-9_]+)\b", pir.original_instruction
    )
    seen: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.append(c)
    return tuple(seen)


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

    # 1. JSON parsing & schema/required fields
    wants_json = "json" in joined
    parsed_json: object | None = None
    if wants_json:
        try:
            parsed_json = json.loads(final_output)
            checks.append(
                OutputCheckResult(
                    check_name="json_syntax",
                    status="passed",
                    detail="Output parsed as valid JSON.",
                )
            )
        except json.JSONDecodeError as exc:
            msg = f"Expected JSON output, got JSONDecodeError: {exc.msg}"
            failures.append(msg)
            checks.append(
                OutputCheckResult(check_name="json_syntax", status="failed", detail=msg)
            )
    else:
        checks.append(
            OutputCheckResult(
                check_name="json_syntax",
                status="not_applicable",
                detail="JSON output was not requested.",
            )
        )

    expected_fields = _extract_expected_json_fields(pir)
    if wants_json and expected_fields:
        if isinstance(parsed_json, dict):
            missing_fields = [f for f in expected_fields if f not in parsed_json]
            if missing_fields:
                msg = f"Missing expected JSON fields: {missing_fields}"
                failures.append(msg)
                checks.append(
                    OutputCheckResult(
                        check_name="required_fields", status="failed", detail=msg
                    )
                )
            else:
                checks.append(
                    OutputCheckResult(
                        check_name="required_fields",
                        status="passed",
                        detail=f"All expected fields present: {list(expected_fields)}",
                    )
                )
        else:
            msg = "JSON object expected for field validation."
            failures.append(msg)
            checks.append(
                OutputCheckResult(
                    check_name="required_fields", status="failed", detail=msg
                )
            )
    else:
        checks.append(
            OutputCheckResult(
                check_name="required_fields",
                status="not_applicable",
                detail="No explicit snake_case JSON fields identified.",
            )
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

    # 4. Prohibited literal content (e.g., "without mentioning X", "excluding X")
    prohibited_checked = False
    for req in pir.explicit_constraints:
        if req.strength != "mandatory":
            continue
        m_excl = re.search(
            r"(?:excluding|without mentioning|must not include)\s+(.+)$",
            req.text,
            flags=re.IGNORECASE,
        )
        if m_excl:
            prohibited_checked = True
            phrase = m_excl.group(1).strip().strip(".").casefold()
            # Check explicit unambiguous token match if phrase is short literal
            tokens = [
                tok
                for tok in re.findall(r"[a-z0-9_-]+", phrase)
                if tok not in {"any", "internal", "the", "a", "an", "ids"}
            ]
            if tokens and all(tok in final_output.casefold() for tok in tokens):
                msg = f"Output appears to violate exclusion constraint '{req.text}'."
                failures.append(msg)
                checks.append(
                    OutputCheckResult(
                        check_name="prohibited_literal_content",
                        status="failed",
                        detail=msg,
                        constraint_ref=req.text,
                    )
                )
            else:
                checks.append(
                    OutputCheckResult(
                        check_name="prohibited_literal_content",
                        status="passed",
                        detail=f"No literal violation detected for '{req.text}'.",
                        constraint_ref=req.text,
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
    semantic_items = [
        *(r.text for r in pir.explicit_constraints),
        *(r.text for r in pir.success_criteria),
        *(r.text for r in pir.verification_requirements),
    ]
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
