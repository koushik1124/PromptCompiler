"""Shared, deliberately bounded recognition of executable output checks."""

import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import Field

from .pir import PIR, Contract, Requirement

VerificationCategory = Literal[
    "json_syntax",
    "json_object",
    "json_array",
    "required_keys",
    "field_type",
    "exact_key_set",
    "prohibited_literal",
    "source_grounding",
    "semantic",
    "external",
    "unknown",
]


class OutputContract(Contract):
    requires_json: bool
    object_required: bool
    array_required: bool
    keys: tuple[str, ...]
    numbers: tuple[str, ...]
    exact_keys: bool
    forbid_fences: bool
    prohibited_literals: tuple[str, ...] = ()
    unresolved: tuple[str, ...]


Mechanism = Literal["structural", "source_grounding", "semantic", "external", "unknown"]


class Obligation(Contract):
    requirement: Requirement
    mechanism: Mechanism
    category: VerificationCategory = "unknown"
    covered: bool
    check: str
    field: str | None = None
    fields: tuple[str, ...] = ()
    expected_type: str | None = None
    prohibited_content: str | None = None
    unresolved_reason: str | None = None


class VerificationDiagnostic(Contract):
    """Sanitized verification classification record for experiment diagnostics."""

    requirement_text: str
    requirement_source: Literal["explicit", "inferred"]
    requirement_strength: Literal["mandatory", "preference"]
    category: VerificationCategory
    mechanism: Mechanism
    contract_parameters: dict[str, Any] = Field(default_factory=dict)
    covered: bool
    unresolved_reason: str | None = None


_IDENT = r"[a-zA-Z_][a-zA-Z0-9_-]*"
_NAME = rf'(?:"{_IDENT}"|\'{_IDENT}\'|`{_IDENT}`|{_IDENT})'
_NAMES = rf"{_NAME}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+){_NAME})*"
_SUBJECT = (
    r"(?:(?:the\s+)?(?:returned\s+|generated\s+|final\s+)?"
    r"(?:output|response|result)(?:\s+(?:string|text|body|payload|content))?)"
)
_COPULA = (
    r"(?:parses\s+as|can\s+be\s+parsed\s+as|is\s+valid\s+as|is|must\s+be|should\s+be)"
)
_FIELD_PREFIX = (
    r"(?:(?:the\s+)?(?:value|type)\s+of\s+)?(?:the\s+)?"
    r"(?:(?:json\s+)?(?:field|key|property|attribute)\s+(?:named\s+)?)?"
)

_LIST = re.compile(
    rf"\b(?P<prefix>extract\s+|(?:keys?|fields?)\b(?:\s*[:=]\s*|\s+)|(?:with|containing)\s+(?:only|exactly)\s+)(?P<names>{_NAMES})"
    r"(?=\s*(?:[.;!]|$|,?\s*\b(?:as|into|from|with|where|under|in|only|without|and no|and numeric|and with|no additional|no extra)\b))",
    re.IGNORECASE,
)
_EXACT = re.compile(
    r"\b(?:exact(?:ly)? (?:(?:the|these) )?(?:keys?|fields?)|only (?:(?:the|these) )?(?:keys?|fields?)|no (?:other|extra|additional) (?:keys?|fields?)|(?:keys?|fields?) [^.;]+ only\b)",
    re.IGNORECASE,
)
_FENCES_CLAUSE = (
    r"(?:"
    rf"(?:{_SUBJECT}\s+)?(?:(?:does\s+not|doesn't|must\s+not|should\s+not|cannot|can't)\s+"
    r"(?:contain|include|have|use)|(?:contains|has|includes)\s+no|is\s+free\s+of|excludes|lacks)\s+"
    r"(?:any\s+)?(?:markdown\s+)?(?:code\s+)?fences?(?:\s+(?:characters?|delimiters?|blocks?|markers?|wrappers?))?"
    r"|"
    r"(?:(?:do\s+not|don't|must\s+not|should\s+not|never)\s+(?:include|use|contain|output|emit|add)\s+|"
    r"zero|no|without|exclude|avoid|prohibit|absence\s+of|for\s+absence\s+of)\s+"
    r"(?:any\s+)?(?:markdown\s+)?(?:code\s+)?fences?(?:\s+(?:characters?|delimiters?|blocks?|markers?|wrappers?))?"
    r"(?:\s+(?:are\s+present|exist|appear))?"
    r")"
)
_FENCES = re.compile(rf"\b{_FENCES_CLAUSE}\b", re.IGNORECASE)
_FENCES_FULL = re.compile(_FENCES_CLAUSE, re.IGNORECASE)

_NUMERIC_SEARCH = re.compile(
    rf"\bnumeric(?:\s+(?:json\s+)?)?(?:(?:field|key|property|attribute)\s+(?:named\s+)?)?({_NAME})"
    rf"|({_NAME})(?:\s+(?:field|key|property|attribute|value))?(?:\s+(?:must\s+be|should\s+be|is|has|as)|\s*:\s*)\s*(?:a\s+|an\s+)?(?:json\s+)?(?:number|numeric)\b",
    re.IGNORECASE,
)
_NUMERIC_PREFIX_FULL = re.compile(
    rf"(?:the\s+)?numeric(?:\s+(?:json\s+)?)?(?:(?:field|key|property|attribute)\s+(?:named\s+)?)?(?P<field>{_NAME})(?:\s+(?:type|value))?",
    re.IGNORECASE,
)
_NUMERIC_PRED_FULL = re.compile(
    rf"{_FIELD_PREFIX}(?P<field>{_NAME})(?:\s+(?:field|key|property|attribute|value|type))?"
    rf"(?:\s+(?:must\s+be|should\s+be|is|has|as)|\s*:\s*)\s*"
    r"(?:(?:a|an)\s+)?(?:valid\s+)?(?:of\s+type\s+)?(?:json\s+)?(?:number|numeric)(?:\s+(?:type|value|field))?",
    re.IGNORECASE,
)

_LITERAL_QUOTED_FULL = re.compile(
    rf"(?:(?:{_SUBJECT}\s+)?(?:does\s+not|doesn't|must\s+not|should\s+not|cannot|can't)\s+"
    r"(?:contain|include|mention|have)|(?:{_SUBJECT}\s+)?(?:contains|has|includes)\s+no|"
    r"(?:without\s+mentioning|excluding|must\s+not\s+include|do\s+not\s+include))\s+"
    r"""(?P<quoted>"[^"\n]+"|'[^'\n]+'|`[^`\n]+`)""",
    re.IGNORECASE,
)
_LITERAL_CONSTRAINT = re.compile(
    r"(?:excluding|without mentioning|must not include|must not contain|does not contain|does not include)\s+(.+)$",
    re.IGNORECASE,
)
_LITERAL_STOPWORDS = frozenset({"any", "internal", "the", "a", "an", "ids"})
_SEMANTIC_EXCLUSION_WORDS = frozenset(
    {
        "accurate",
        "accuracy",
        "bias",
        "claim",
        "claims",
        "error",
        "errors",
        "factual",
        "hallucination",
        "hallucinations",
        "inaccuracies",
        "inaccuracy",
        "inaccurate",
        "information",
        "lies",
        "opinion",
        "opinions",
        "personal",
        "private",
        "recommendation",
        "recommendations",
        "sensitive",
        "speculation",
        "unsupported",
    }
)

_RESERVED = {
    "the",
    "a",
    "an",
    "all",
    "each",
    "any",
    "some",
    "every",
    "required",
    "its",
    "values",
    "value",
    "fields",
    "field",
    "keys",
    "key",
    "property",
    "attribute",
    "number",
    "format",
    "output",
    "response",
    "result",
    "string",
    "text",
    "json",
    "object",
    "array",
    "only",
    "in",
    "from",
    "as",
    "and",
    "must",
    "is",
    "are",
    "without",
    "with",
    "no",
    "numeric",
    "named",
    "specified",
    "information",
    "requested",
    "relevant",
    "unspecified",
    "unknown",
    "strings",
    "type",
}


def _name(value: str) -> str:
    return value.strip().strip("\x22'\x60")


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


def extract_prohibited_literal(text: str) -> str | None:
    """Extract an unambiguous prohibited literal target phrase, if any."""
    normalized = _collapse_ws(text).rstrip(". ").strip()
    if _FENCES.search(normalized):
        return None
    quoted_match = _LITERAL_QUOTED_FULL.fullmatch(normalized)
    if quoted_match:
        return _name(quoted_match.group("quoted"))
    excl_match = _LITERAL_CONSTRAINT.search(normalized)
    if not excl_match:
        return None
    raw_phrase = excl_match.group(1).strip().strip(".")
    unquoted = (
        _name(raw_phrase)
        if (
            len(raw_phrase) >= 2
            and raw_phrase[0] == raw_phrase[-1]
            and raw_phrase[0] in ("'", '"', "`")
        )
        else raw_phrase
    )
    words = [w.casefold() for w in re.findall(r"[a-zA-Z0-9_-]+", unquoted)]
    if not words:
        return None
    if any(w in _SEMANTIC_EXCLUSION_WORDS for w in words):
        return None
    return unquoted


def prohibited_literal_tokens(phrase: str) -> tuple[str, ...]:
    """Return lowercase literal tokens checked by deterministic containment."""
    return tuple(
        tok
        for tok in re.findall(r"[a-z0-9_-]+", phrase.casefold())
        if tok not in _LITERAL_STOPWORDS
    )


def prohibited_literal_violated(phrase: str, output: str) -> bool:
    """Return True when deterministic prohibited literal tokens appear in output."""
    tokens = prohibited_literal_tokens(phrase)
    lowered = output.casefold()
    return bool(tokens) and all(tok in lowered for tok in tokens)


def _strip_leading_verb(text: str) -> str:
    collapsed = _collapse_ws(text).rstrip(". ").strip()
    return re.sub(
        r"^(?:verify|validate|ensure|check|confirm|assert|enforce|make sure)(?:\s+(?:that|whether))?\s+",
        "",
        collapsed,
        flags=re.IGNORECASE,
    ).strip()


def _extract_numeric_field(text: str) -> str | None:
    m_pred = _NUMERIC_PRED_FULL.fullmatch(text)
    if m_pred:
        raw = m_pred.group("field")
        if raw.casefold() not in _RESERVED:
            return _name(raw)
        return None
    m_pref = _NUMERIC_PREFIX_FULL.fullmatch(text)
    if m_pref:
        raw = m_pref.group("field")
        if raw.casefold() not in _RESERVED:
            return _name(raw)
        return None
    return None


def output_contract(pir: PIR) -> OutputContract:
    """Read explicit output clauses. Avoid treating arbitrary source tokens as keys."""
    clauses = tuple(
        dict.fromkeys(
            r.text
            for r in (*pir.explicit_constraints, *pir.output_requirements)
            if r.source == "explicit" and r.strength == "mandatory"
        )
    )
    instruction = pir.original_instruction
    for excerpt in (
        *pir.available_context,
        *(
            r.text
            for r in (*pir.explicit_constraints, *pir.output_requirements)
            if r.strength == "preference"
        ),
    ):
        if excerpt not in clauses:
            instruction = instruction.replace(excerpt, " ")
    texts = (*clauses, instruction)
    wants_json = any(re.search(r"\bjson\b", t, re.IGNORECASE) for t in clauses) or bool(
        re.search(
            r"\b(?:return|output|produce|provide|emit|as|into|in)\s+(?:only )?(?:a |an )?(?:(?:raw|strict|valid) )*json\b",
            instruction,
            re.IGNORECASE,
        )
    )
    fences = any(_FENCES.search(_collapse_ws(t)) for t in texts)
    prohibited_literals: dict[str, None] = {}
    for req in (*pir.explicit_constraints, *pir.output_requirements):
        if req.source == "explicit" and req.strength == "mandatory":
            lit = extract_prohibited_literal(req.text)
            if lit and prohibited_literal_tokens(lit):
                prohibited_literals[lit] = None

    keys: dict[str, None] = {}
    numbers: dict[str, None] = {}
    unresolved: list[str] = []
    obj = array = exact = False
    if wants_json:
        obj = any(re.search(r"\bjson object\b", t, re.IGNORECASE) for t in texts)
        array = any(re.search(r"\bjson array\b", t, re.IGNORECASE) for t in texts)
        exact = any(_EXACT.search(_collapse_ws(t)) for t in texts)
        for text in texts:
            norm_text = _collapse_ws(text)
            for match in _LIST.finditer(norm_text):
                raw_names = re.split(
                    r"\s*,\s*(?:and\s+)?|\s+and\s+", match["names"], flags=re.IGNORECASE
                )
                if any(n.casefold() in _RESERVED for n in raw_names):
                    continue
                if match["prefix"].lower().startswith("extract") and not re.match(
                    r"\s+(?:as|into|in|from)\b",
                    norm_text[match.end() :],
                    re.IGNORECASE,
                ):
                    continue
                if match["prefix"].lower().startswith(("with ", "containing ")):
                    exact = True
                keys.update(dict.fromkeys(_name(n) for n in raw_names))
        if not keys and (
            exact
            or any(
                re.search(
                    r"\b(?:required |with |these |following )(?:keys|fields)\b",
                    t,
                    re.IGNORECASE,
                )
                for t in texts
            )
        ):
            unresolved.append("Required JSON keys cannot be determined")
        for text in texts:
            norm_text = _collapse_ws(text)
            for match in _NUMERIC_SEARCH.finditer(norm_text):
                raw = match[1] or match[2]
                name = _name(raw)
                if name in keys or (
                    raw.casefold() not in _RESERVED
                    and (
                        match[2]
                        or re.match(
                            r"\s*(?:$|[.;,]|\b(?:and|from|without|with|only)\b)",
                            norm_text[match.end() :],
                            re.IGNORECASE,
                        )
                    )
                ):
                    numbers[name] = None
                    keys[name] = None
        if not numbers and any(
            re.search(r"\bnumeric\b", t, re.IGNORECASE) for t in texts
        ):
            unresolved.append("Numeric JSON field cannot be determined")
        if obj and array:
            unresolved.append("Ambiguous JSON container type")
    return OutputContract(
        requires_json=wants_json,
        object_required=obj or (bool(keys) and not array),
        array_required=array,
        keys=tuple(keys),
        numbers=tuple(numbers),
        exact_keys=exact and bool(keys),
        forbid_fences=fences,
        prohibited_literals=tuple(prohibited_literals),
        unresolved=tuple(unresolved),
    )


def classify(req: Requirement, contract: OutputContract, pir: PIR) -> Obligation:
    """Only claim coverage for a complete supported check, never a keyword hit."""

    def result(
        mechanism: Mechanism,
        category: VerificationCategory,
        check: str,
        *,
        field: str | None = None,
        fields: tuple[str, ...] = (),
        expected_type: str | None = None,
        prohibited_content: str | None = None,
        unresolved_reason: str | None = None,
    ) -> Obligation:
        return Obligation(
            requirement=req,
            mechanism=mechanism,
            category=category,
            covered=mechanism not in ("unknown", "external"),
            check=check,
            field=field,
            fields=fields,
            expected_type=expected_type,
            prohibited_content=prohibited_content,
            unresolved_reason=unresolved_reason,
        )

    text = _strip_leading_verb(req.text)

    if contract.requires_json:
        if re.fullmatch(
            rf"(?:{_SUBJECT}\s+{_COPULA}\s+)?(?:a\s+|an\s+)?(?:valid\s+|raw\s+|strict\s+|well-formed\s+)?json(?:\s+(?:syntax|validity|format))?",
            text,
            re.IGNORECASE,
        ):
            return result("structural", "json_syntax", "json_syntax")

        if re.fullmatch(
            rf"(?:{_SUBJECT}\s+{_COPULA}\s+)?(?:a\s+|an\s+)?(?:valid\s+|raw\s+|strict\s+|well-formed\s+)?json\s+object(?:\s+(?:type|syntax|format))?",
            text,
            re.IGNORECASE,
        ):
            if contract.object_required:
                return result("structural", "json_object", "json_object")
            return result(
                "unknown",
                "unknown",
                "No supported verification mechanism",
                unresolved_reason="Output contract does not establish a JSON object requirement",
            )

        if contract.array_required and re.fullmatch(
            rf"(?:{_SUBJECT}\s+{_COPULA}\s+)?(?:a\s+|an\s+)?(?:valid\s+|raw\s+|strict\s+|well-formed\s+)?json\s+array(?:\s+(?:type|syntax|format))?",
            text,
            re.IGNORECASE,
        ):
            return result("structural", "json_array", "json_array")

        if contract.keys and re.fullmatch(
            rf"(?:(?:{_SUBJECT}|the\s+json\s+object|json\s+object)\s+(?:contains|includes|has)\s+)?(?:all\s+)?required\s+(?:json\s+)?(?:keys|fields)(?:\s+(?:are|exist)\s+(?:present|included)|(?:\s+are)?\s+present)?",
            text,
            re.IGNORECASE,
        ):
            return result(
                "structural", "required_keys", "required_fields", fields=contract.keys
            )

        exact_listed = re.fullmatch(
            rf"(?:(?:{_SUBJECT}|the\s+json\s+object|json\s+object|object)\s+(?:contains|includes|has)\s+)(?:only|exactly)\s+(?:the\s+)?(?:required\s+)?(?:json\s+)?(?:keys|fields)(?:\s*[: ]+\s*(?P<names>{_NAMES}))?(?:\s+(?:are|is)\s+(?:present|included))?",
            text,
            re.IGNORECASE,
        )
        if exact_listed:
            names_grp = exact_listed.group("names")
            requested = (
                tuple(
                    _name(n)
                    for n in re.split(
                        r"\s*,\s*(?:and\s+)?|\s+and\s+",
                        names_grp,
                        flags=re.IGNORECASE,
                    )
                )
                if names_grp
                else contract.keys
            )
            if (
                contract.exact_keys
                and contract.keys
                and set(requested) == set(contract.keys)
            ):
                return result(
                    "structural", "exact_key_set", "exact_keys", fields=contract.keys
                )
            return result(
                "unknown",
                "unknown",
                "No supported verification mechanism",
                unresolved_reason="Exact key-set restriction is not established in output contract",
            )

        listed = re.fullmatch(
            rf"(?:(?:{_SUBJECT}|the\s+json\s+object|json\s+object|object)\s+(?:contains|includes|has|returns)\s+)?(?:all\s+)?(?:the\s+|required\s+)?(?:json\s+)?(?:keys|fields)(?:\s+named)?[: ]+\s*(?P<names>{_NAMES})(?:\s+(?:are|is)\s+(?:present|included|returned))?",
            text,
            re.IGNORECASE,
        )
        if listed:
            requested_keys = tuple(
                _name(n)
                for n in re.split(
                    r"\s*,\s*(?:and\s+)?|\s+and\s+",
                    listed.group("names"),
                    flags=re.IGNORECASE,
                )
            )
            if set(requested_keys).issubset(contract.keys):
                return result(
                    "structural",
                    "required_keys",
                    "required_fields",
                    fields=requested_keys,
                )
            return result(
                "unknown",
                "unknown",
                "No supported verification mechanism",
                fields=requested_keys,
                unresolved_reason=f"Requested keys {list(requested_keys)} are not all declared in output contract",
            )

        single_present = re.fullmatch(
            rf"(?:the\s+)?(?P<field>{_NAME})\s+(?:field|key)\s+is\s+(?:present|included|returned)",
            text,
            re.IGNORECASE,
        )
        if single_present:
            fname = _name(single_present.group("field"))
            if fname in contract.keys:
                return result(
                    "structural", "required_keys", "required_fields", fields=(fname,)
                )
            return result(
                "unknown",
                "unknown",
                "No supported verification mechanism",
                field=fname,
                unresolved_reason=f"Field '{fname}' is not declared in output contract",
            )

        numeric_field = _extract_numeric_field(text)
        if numeric_field is not None:
            if numeric_field in contract.numbers:
                return result(
                    "structural",
                    "field_type",
                    "numeric_type",
                    field=numeric_field,
                    expected_type="number",
                )
            return result(
                "unknown",
                "unknown",
                "No supported verification mechanism",
                field=numeric_field,
                expected_type="number",
                unresolved_reason=f"Field '{numeric_field}' is not declared numeric in output contract",
            )

        source = re.fullmatch(
            rf"(?:the\s+)?(?P<field>{_NAME})(?:\s+(?:field|key|value))?\s+(?:appears|occurs)\s+verbatim\s+in\s+(?:the\s+)?(?:supplied\s+|provided\s+)?context",
            text,
            re.IGNORECASE,
        )
        if source:
            sname = _name(source.group("field"))
            if (
                not contract.array_required
                and sname in contract.keys
                and pir.available_context
            ):
                return result(
                    "source_grounding",
                    "source_grounding",
                    "verbatim_context",
                    field=sname,
                )
            return result(
                "unknown",
                "unknown",
                "No supported verification mechanism",
                field=sname,
                unresolved_reason="Source grounding requires an object field declared in contract and supplied context",
            )

    if contract.forbid_fences and _FENCES_FULL.fullmatch(text):
        return result(
            "structural",
            "prohibited_literal",
            "no_markdown_fences",
            prohibited_content="markdown fences",
        )

    literal = extract_prohibited_literal(req.text)
    if literal is not None and prohibited_literal_tokens(literal):
        quoted_in_req = _LITERAL_QUOTED_FULL.fullmatch(text)
        if quoted_in_req or literal in contract.prohibited_literals:
            return result(
                "structural",
                "prohibited_literal",
                "prohibited_literal_content",
                prohibited_content=literal,
            )

    if re.search(
        r"\b(?:official|external|live|current|web|peer-reviewed|sec filings?|online|unavailable\s+sources?|missing\s+sources?|unprovided\s+sources?)\b",
        text,
        re.IGNORECASE,
    ):
        return result(
            "external",
            "external",
            "retrieval_required",
            unresolved_reason="Requires external or unavailable source verification",
        )

    if re.search(
        r"\b(?:semantic|semantics|accurately|accuracy|accurate|factual|factually|facts?|claims?|correctness|correct|consistent|consistency|faithful|meaning|arithmetic|calculations?|security|invariants?|latency|thresholds?|rollback|margin|numbers|against (?:the )?(?:supplied|provided|source|notes|context)|matches? (?:the )?(?:source|context))\b",
        text,
        re.IGNORECASE,
    ):
        return result("semantic", "semantic", "internal_model_checking")

    return result(
        "unknown",
        "unknown",
        "No supported verification mechanism",
        unresolved_reason=f"No supported verification mechanism matched requirement: {req.text}",
    )


def obligation_diagnostic(
    obligation: Obligation,
    *,
    sanitizer: Callable[[str], str] | None = None,
) -> VerificationDiagnostic:
    """Convert an Obligation into a sanitized diagnostic summary record."""
    clean = sanitizer if sanitizer is not None else (lambda s: s)
    params: dict[str, Any] = {"check": obligation.check}
    if obligation.field is not None:
        params["field"] = clean(obligation.field)
    if obligation.fields:
        params["fields"] = [clean(f) for f in obligation.fields]
    if obligation.expected_type is not None:
        params["expected_type"] = obligation.expected_type
    if obligation.prohibited_content is not None:
        params["prohibited_content"] = clean(obligation.prohibited_content)
    return VerificationDiagnostic(
        requirement_text=clean(obligation.requirement.text),
        requirement_source=obligation.requirement.source,
        requirement_strength=obligation.requirement.strength,
        category=obligation.category,
        mechanism=obligation.mechanism,
        contract_parameters=params,
        covered=obligation.covered,
        unresolved_reason=(
            clean(obligation.unresolved_reason)
            if obligation.unresolved_reason is not None
            else None
        ),
    )
