import re
from typing import Literal

from ..pir import PIR, Category, Complexity, Contract, Gap, Requirement
from ..verification import Obligation, classify, output_contract

TriState = Literal["yes", "no", "unknown"]
FeatureSource = Literal["explicit", "inferred", "mixed", "none"]
ObjectiveRelationship = Literal[
    "none",
    "single",
    "multi_objective_sequential",
    "multi_objective_parallel",
    "unknown",
]

CAPABILITY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "web_search": (
        "web",
        "search",
        "internet",
        "online",
        "price",
        "current",
        "eu",
        "publication",
        "retrieval",
        "live",
    ),
    "sec_filings": ("sec", "filing", "edgar", "market cap", "revenue"),
    "filesystem": ("file", "csv", "spreadsheet", "document", "attachment"),
    "repo_access": ("repository", "repo", "codebase", "git", "checkout"),
    "api_access": ("api", "endpoint", "sandbox", "staging", "key", "database"),
}


class FeatureAssessment(Contract):
    value: TriState
    source: FeatureSource
    evidence: tuple[str, ...] = ()


class TaskFeatures(Contract):
    task_category: Category
    task_complexity: Complexity
    has_primary_objective: bool
    objective_count: int
    objective_relationships: ObjectiveRelationship
    sequential_dependencies: FeatureAssessment
    decomposability: FeatureAssessment
    reasoning_requirements: FeatureAssessment
    creativity_requirements: FeatureAssessment
    evidence_requirements: FeatureAssessment
    external_knowledge_requirements: FeatureAssessment
    structured_output_requirements: FeatureAssessment
    verification_requirements: FeatureAssessment
    verification_is_mandatory: bool
    verification_obligations: tuple[Obligation, ...]
    model_verification_required: bool
    unresolved_verification: tuple[str, ...]
    raw_constraint_count: int
    raw_mandatory_constraint_count: int
    distinct_constraint_count: int
    external_verification_required: bool
    objective_answer_comparability: FeatureAssessment
    available_examples: FeatureAssessment
    has_negative_constraints: bool
    mandatory_constraints: tuple[str, ...]
    preference_constraints: tuple[str, ...]
    mandatory_constraint_count: int
    preference_constraint_count: int
    blocking_ambiguities: tuple[str, ...]
    non_blocking_ambiguities: tuple[str, ...]
    contradictions: tuple[str, ...]
    execution_budget_items: tuple[str, ...]
    has_explicit_budget_preference: bool
    required_capabilities: tuple[str, ...]
    mandatory_required_capabilities: tuple[str, ...]
    available_capabilities: tuple[str, ...]
    unmet_required_capabilities: tuple[str, ...]
    missing_mandatory_inputs: tuple[str, ...]


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9:./_-]+", " ", text.casefold()).split())


def _combine_sources(items: list[Requirement]) -> FeatureSource:
    if not items:
        return "none"
    sources = {r.source for r in items}
    if sources == {"explicit"}:
        return "explicit"
    if sources == {"inferred"}:
        return "inferred"
    return "mixed"


def _has_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    normed = f" {_norm(text)} "
    return any(f" {p} " in normed or p in normed for p in phrases)


def _capability_satisfied(req_text: str, available: tuple[str, ...]) -> bool:
    if not available:
        return False
    norm_req = _norm(req_text)
    norm_avail = [_norm(a) for a in available]
    for av in norm_avail:
        if av and (av == norm_req or av in norm_req or norm_req in av):
            return True
    for cap_family, keywords in CAPABILITY_SYNONYMS.items():
        if any(av == cap_family or cap_family in av for av in norm_avail) and any(
            kw in norm_req for kw in keywords
        ):
            return True
    return any(
        av in ("retrieval", "web_retrieval", "all_tools") for av in norm_avail
    ) and any(
        kw in norm_req
        for kw in (
            "web",
            "search",
            "price",
            "current",
            "publication",
            "sec",
            "filing",
            "citation",
            "source",
        )
    )


def extract_features(
    pir: PIR, available_capabilities: tuple[str, ...] = ()
) -> TaskFeatures:
    """Extract deterministic task features from a validated PIR without LLM calls."""
    obj_count = (1 if pir.primary_objective is not None else 0) + len(
        pir.secondary_objectives
    )

    all_explicit = [
        r
        for r in (
            *pir.explicit_constraints,
            *(x for x in pir.output_requirements if x.source == "explicit"),
            *(x for x in pir.execution_budget_preferences if x.source == "explicit"),
        )
        if r.source == "explicit"
    ]
    mandatory_constraints = tuple(
        dict.fromkeys(r.text for r in all_explicit if r.strength == "mandatory")
    )
    preference_constraints = tuple(
        dict.fromkeys(
            r.text
            for r in all_explicit
            if r.strength == "preference" and r.text not in mandatory_constraints
        )
    )

    negative_phrases = (
        "without",
        "never",
        "excluding",
        "exclude",
        "must not",
        "do not",
        "don't",
        "no ",
        "avoid",
        "forbid",
        "prohibit",
        "only ",
    )
    has_negative_constraints = any(
        _has_phrase(c, negative_phrases) for c in mandatory_constraints
    )

    # Distinguish dependent actions from attributes of one output.
    actions = [
        *([pir.primary_objective] if pir.primary_objective else []),
        *pir.instructions,
        *pir.secondary_objectives,
    ]
    # Match a dependent action in a single instruction or across adjacent
    # operations. Do not concatenate duplicate primary and step descriptions.
    seq_reqs: list[Requirement] = []
    seq_evidence: list[str] = []
    producer = re.compile(
        r"\b(?:calculate|compute|derive|solve|extract|determine|estimate|generate|summarize|build|parse|filter|find|identify|sort|clean|normalize|create|write|analyze|convert|translate|collect|prepare|draft)\b",
        re.IGNORECASE,
    )
    consumer = re.compile(
        r"\b(?:use|using|based on|feed|apply .{1,32} to|(?:calculate|compute|derive|generate|predict|estimate) .{1,40} from)\s+(?:the\s+)?(?:that|those|these|it|previous|resulting|computed|calculated|extracted|intermediate|result|output|subtotal|summary|filtered|derived)\b"
        r"|\b(?:rank|summarize|transform|filter|multiply|divide|sort|translate|compare|convert|apply|normalize|analyze)\s+(?:it|them|those|that|these|the (?:result|output|extracted|filtered|computed))\b",
        re.IGNORECASE,
    )
    math_chain = re.compile(
        r"\b(?:compute|calculate|derive|solve|estimate)\b.{1,220}?\b(?:evaluate|solve|apply|verify|test sensitivity|compare|add|subtract|multiply|divide)\b"
        r"|\b(?:calculate|compute)\b.{1,180}\b(?:total|subtotal)\b.{1,180}\b(?:discount|surcharge|tax)\b",
        re.IGNORECASE,
    )
    for group in (pir.instructions, pir.secondary_objectives, tuple(actions[:1])):
        text = " ".join(dict.fromkeys(r.text for r in group))
        first = producer.search(text)
        if first and (consumer.search(text, first.end()) or math_chain.search(text)):
            seq_reqs.extend(group)
    if math_chain.search(pir.original_instruction) and pir.primary_objective:
        seq_reqs.append(pir.primary_objective)
    if seq_reqs:
        seq_evidence.extend(dict.fromkeys(req.text for req in seq_reqs))
    if seq_evidence:
        seq_assessment = FeatureAssessment(
            value="yes",
            source=_combine_sources(seq_reqs),
            evidence=tuple(seq_evidence),
        )
    elif pir.task_complexity == Complexity.UNKNOWN and obj_count == 0:
        seq_assessment = FeatureAssessment(value="unknown", source="none")
    else:
        seq_assessment = FeatureAssessment(value="no", source="none")

    # Objective relationships
    if obj_count == 0:
        obj_rel: ObjectiveRelationship = "none"
    elif obj_count == 1:
        obj_rel = "single"
    elif seq_assessment.value == "yes":
        obj_rel = "multi_objective_sequential"
    elif pir.task_complexity == Complexity.UNKNOWN:
        obj_rel = "unknown"
    else:
        obj_rel = "multi_objective_parallel"

    # Decomposability
    decomp_evidence: list[str] = []
    if pir.task_complexity in (Complexity.MODERATE, Complexity.COMPLEX):
        decomp_evidence.append(f"task_complexity={pir.task_complexity.value}")
    if obj_count >= 2 and pir.task_complexity != Complexity.SIMPLE:
        decomp_evidence.append(f"objective_count={obj_count}")
    decomp_evidence.extend(seq_evidence)
    if decomp_evidence:
        decomp_assessment = FeatureAssessment(
            value="yes", source="inferred", evidence=tuple(decomp_evidence)
        )
    elif pir.task_complexity == Complexity.UNKNOWN:
        decomp_assessment = FeatureAssessment(value="unknown", source="none")
    else:
        decomp_assessment = FeatureAssessment(value="no", source="none")

    # Reasoning requirements (structural + task signals, not category alone)
    reasoning_phrases = (
        "prove",
        "proof",
        "calculate",
        "compute",
        "derive",
        "solve",
        "equation",
        "theorem",
        "algorithm",
        "debug",
        "diagnose",
        "root cause",
        "race condition",
        "compare",
        "evaluate",
        "trade-off",
        "tradeoff",
        "optimize",
        "complexity",
        "audit",
        "validate",
        "rate limiter",
        "probability",
        "reasoning",
    )
    reason_reqs: list[Requirement] = []
    reason_evidence: list[str] = []
    for req in (
        *([pir.primary_objective] if pir.primary_objective else []),
        *pir.secondary_objectives,
        *pir.instructions,
        *pir.explicit_constraints,
    ):
        if _has_phrase(req.text, reasoning_phrases):
            reason_reqs.append(req)
            reason_evidence.append(req.text)
    if pir.task_category in (
        Category.SOFTWARE,
        Category.ANALYSIS,
        Category.RESEARCH,
    ) and pir.task_complexity in (Complexity.MODERATE, Complexity.COMPLEX):
        reason_evidence.append(f"{pir.task_category.value}:{pir.task_complexity.value}")

    if reason_evidence:
        reason_assessment = FeatureAssessment(
            value="yes",
            source=_combine_sources(reason_reqs) if reason_reqs else "inferred",
            evidence=tuple(reason_evidence),
        )
    elif pir.task_category == Category.UNKNOWN or (
        pir.task_complexity == Complexity.UNKNOWN and obj_count == 0
    ):
        reason_assessment = FeatureAssessment(value="unknown", source="none")
    else:
        reason_assessment = FeatureAssessment(value="no", source="none")

    # Creativity requirements
    creative_phrases = (
        "poem",
        "story",
        "storyboard",
        "novel",
        "fiction",
        "creative",
        "cinematic",
        "lighting",
        "tone",
        "playful",
        "motivational",
        "brainstorm",
        "metaphor",
        "visual style",
        "character",
        "dialogue",
        "camera",
        "shot",
    )
    creative_reqs: list[Requirement] = []
    creative_evidence: list[str] = []
    if pir.task_category == Category.VIDEO:
        creative_evidence.append("task_category=creative_video")
    for req in (
        *([pir.primary_objective] if pir.primary_objective else []),
        *pir.secondary_objectives,
        *pir.explicit_constraints,
        *pir.output_requirements,
    ):
        if _has_phrase(req.text, creative_phrases):
            creative_reqs.append(req)
            creative_evidence.append(req.text)

    if creative_evidence:
        creative_assessment = FeatureAssessment(
            value="yes",
            source=_combine_sources(creative_reqs) if creative_reqs else "inferred",
            evidence=tuple(creative_evidence),
        )
    elif pir.task_category == Category.UNKNOWN:
        creative_assessment = FeatureAssessment(value="unknown", source="none")
    else:
        creative_assessment = FeatureAssessment(value="no", source="none")

    contract = output_contract(pir)
    obligations = tuple(
        classify(req, contract, pir) for req in pir.verification_requirements
    )
    local = {
        o.requirement.text
        for o in obligations
        if o.mechanism in ("structural", "source_grounding")
    }

    def remaining_directives(text: str) -> str:
        for directive in sorted(local, key=len, reverse=True):
            text = text.replace(directive, " ")
        return text

    # Evidence requirements & External knowledge requirements
    evidence_phrases = (
        "cite",
        "cited",
        "citation",
        "citations",
        "peer-reviewed",
        "provide sources",
        "with sources",
        "source citations",
        "sec filing",
        "official",
        "publication",
        "evidence",
        "benchmark",
        "verify",
    )
    ev_reqs: list[Requirement] = []
    ev_evidence: list[str] = []
    for req in (
        *([pir.primary_objective] if pir.primary_objective else []),
        *pir.explicit_constraints,
        *pir.verification_requirements,
        *pir.required_external_capabilities,
    ):
        if _has_phrase(remaining_directives(req.text), evidence_phrases):
            ev_reqs.append(req)
            ev_evidence.append(req.text)
    if ev_evidence:
        evidence_assessment = FeatureAssessment(
            value="yes",
            source=_combine_sources(ev_reqs),
            evidence=tuple(ev_evidence),
        )
    elif pir.task_category == Category.UNKNOWN:
        evidence_assessment = FeatureAssessment(value="unknown", source="none")
    else:
        evidence_assessment = FeatureAssessment(value="no", source="none")

    # External knowledge / capability requirements
    ext_phrases = (
        "current ",
        "live ",
        "latest ",
        "sec filing",
        "official eu",
        "staging",
        "internal ",
        "attached",
        "uploaded",
        "repository",
        "price",
    )
    ext_reqs: list[Requirement] = list(pir.required_external_capabilities)
    ext_evidence: list[str] = [r.text for r in pir.required_external_capabilities]
    for req in (
        *([pir.primary_objective] if pir.primary_objective else []),
        *pir.input_requirements,
        *pir.explicit_constraints,
    ):
        if _has_phrase(req.text, ext_phrases):
            ext_reqs.append(req)
            if req.text not in ext_evidence:
                ext_evidence.append(req.text)
    if any(a.category == Gap.RESOURCE for a in pir.ambiguities):
        ext_evidence.append("ambiguity:missing_external_resources")

    if ext_evidence:
        ext_assessment = FeatureAssessment(
            value="yes",
            source=_combine_sources(ext_reqs) if ext_reqs else "inferred",
            evidence=tuple(ext_evidence),
        )
    elif pir.task_category == Category.UNKNOWN:
        ext_assessment = FeatureAssessment(value="unknown", source="none")
    else:
        ext_assessment = FeatureAssessment(value="no", source="none")

    # Structured output requirements
    struct_phrases = (
        "json",
        "yaml",
        "csv",
        "xml",
        "schema",
        "table",
        "markdown",
        "bullet",
        "exit code",
        "fields",
        "columns",
        "9:16",
        "storyboard",
        "specification",
        "rest endpoint",
        "words",
        "lines",
        "seconds",
    )
    struct_reqs: list[Requirement] = [
        r for r in pir.output_requirements if r.source == "explicit"
    ]
    struct_evidence: list[str] = [r.text for r in struct_reqs]
    for req in (*pir.explicit_constraints, *pir.output_requirements):
        if _has_phrase(req.text, struct_phrases):
            struct_reqs.append(req)
            if req.text not in struct_evidence:
                struct_evidence.append(req.text)
    if struct_evidence:
        struct_assessment = FeatureAssessment(
            value="yes",
            source=_combine_sources(struct_reqs),
            evidence=tuple(struct_evidence),
        )
    elif any(a.category == Gap.FORMAT for a in pir.ambiguities):
        struct_assessment = FeatureAssessment(
            value="unknown",
            source="inferred",
            evidence=("undefined_output_format",),
        )
    elif pir.task_category == Category.UNKNOWN:
        struct_assessment = FeatureAssessment(value="unknown", source="none")
    else:
        struct_assessment = FeatureAssessment(value="no", source="none")

    # Verification requirements (distinguish explicit vs inferred, and mandatory vs preference)
    verif_reqs = list(pir.verification_requirements)
    verif_evidence = [r.text for r in verif_reqs]
    verif_phrases = (
        "verify",
        "verification",
        "validate",
        "check ",
        "audit",
        "test",
        "unit test",
        "integration test",
        "cite",
        "cited",
        "citation",
        "must state",
        "exit code",
        "within ",
        "at most",
    )
    for req in (
        *([pir.primary_objective] if pir.primary_objective else []),
        *pir.instructions,
        *pir.explicit_constraints,
        *pir.success_criteria,
    ):
        if _has_phrase(req.text, verif_phrases):
            verif_reqs.append(req)
            if req.text not in verif_evidence:
                verif_evidence.append(req.text)

    verif_mandatory = any(
        r.strength == "mandatory" for r in pir.verification_requirements
    ) or any(
        _has_phrase(
            r.text, ("verify", "verification", "validate", "audit", "cite", "citation")
        )
        and r.strength == "mandatory"
        for r in (
            *([pir.primary_objective] if pir.primary_objective else []),
            *pir.explicit_constraints,
            *pir.instructions,
        )
    )
    unresolved = [
        *contract.unresolved,
        *(
            o.requirement.text
            for o in obligations
            if o.requirement.strength == "mandatory" and o.mechanism == "unknown"
        ),
    ]
    model_required = any(
        o.mechanism in ("semantic", "external")
        and o.requirement.strength == "mandatory"
        for o in obligations
    )
    # Preserve explicit verification directives outside the verification list.
    model_required |= any(
        r.strength == "mandatory"
        and classify(r, contract, pir).mechanism
        not in ("structural", "source_grounding")
        and re.search(
            r"\b(?:verify|verification|validate|audit|cite|citation)\b",
            remaining_directives(r.text),
            re.IGNORECASE,
        )
        is not None
        for r in actions + list(pir.explicit_constraints)
    )
    external_verif_required = (
        any(o.mechanism == "external" for o in obligations)
        or (evidence_assessment.value == "yes" and ext_assessment.value == "yes")
        or any(
            r.text not in local
            and re.search(
                r"\b(?:sec|official|peer-reviewed|current|external)\b",
                r.text,
                re.IGNORECASE,
            )
            is not None
            for r in (
                *pir.verification_requirements,
                *pir.required_external_capabilities,
            )
        )
    )

    if verif_evidence:
        verif_assessment = FeatureAssessment(
            value="yes",
            source=_combine_sources(verif_reqs),
            evidence=tuple(verif_evidence),
        )
    elif pir.task_category == Category.UNKNOWN:
        verif_assessment = FeatureAssessment(value="unknown", source="none")
    else:
        verif_assessment = FeatureAssessment(value="no", source="none")

    # Objective answer comparability (needed for Self-Consistency)
    comparable_phrases = (
        "calculate",
        "compute",
        "equation",
        "math",
        "prove",
        "derive",
        "solve",
        "extract",
        "classify",
        "count",
        "how many",
        "which ",
        "exit code",
        "algorithm",
        "complexity",
        "bug",
        "race condition",
    )
    comp_evidence: list[str] = []
    if creative_assessment.value == "yes":
        comp_assessment = FeatureAssessment(
            value="no",
            source=creative_assessment.source,
            evidence=creative_assessment.evidence,
        )
    else:
        comp_reqs: list[Requirement] = []
        for req in (
            *([pir.primary_objective] if pir.primary_objective else []),
            *pir.explicit_constraints,
        ):
            if _has_phrase(req.text, comparable_phrases):
                comp_reqs.append(req)
                comp_evidence.append(req.text)
        if comp_evidence or (
            pir.task_category in (Category.SOFTWARE, Category.ANALYSIS)
            and reason_assessment.value == "yes"
            and struct_assessment.value == "yes"
        ):
            comp_assessment = FeatureAssessment(
                value="yes",
                source=_combine_sources(comp_reqs) if comp_reqs else "inferred",
                evidence=tuple(comp_evidence)
                if comp_evidence
                else ("deterministic_analysis_or_code",),
            )
        elif pir.task_category == Category.UNKNOWN or pir.primary_objective is None:
            comp_assessment = FeatureAssessment(value="unknown", source="none")
        else:
            comp_assessment = FeatureAssessment(value="no", source="none")

    # Available examples (strictly grounded in supplied context / provided inputs)
    example_phrases = (
        "example",
        "examples",
        "sample",
        "samples",
        "demonstration",
        "->",
    )
    ex_evidence: list[str] = []
    for ctx in pir.available_context:
        if _has_phrase(ctx, example_phrases):
            ex_evidence.append(ctx)
    for inp in pir.input_requirements:
        if inp.availability == "provided" and _has_phrase(inp.text, example_phrases):
            ex_evidence.append(inp.text)
    if ex_evidence:
        examples_assessment = FeatureAssessment(
            value="yes", source="explicit", evidence=tuple(ex_evidence)
        )
    else:
        examples_assessment = FeatureAssessment(value="no", source="none")

    # Ambiguities, contradictions, missing inputs, capabilities
    blocking_ambs = tuple(
        f"{a.category.value}: {a.detail}" for a in pir.ambiguities if a.blocking
    )
    non_blocking_ambs = tuple(
        f"{a.category.value}: {a.detail}" for a in pir.ambiguities if not a.blocking
    )
    contradictions = tuple(
        f"'{c.first}' vs '{c.second}': {c.explanation}" for c in pir.contradictions
    )
    budget_items = tuple(r.text for r in pir.execution_budget_preferences)
    has_explicit_budget = any(
        r.source == "explicit" for r in pir.execution_budget_preferences
    )
    required_caps = tuple(r.text for r in pir.required_external_capabilities)
    mandatory_caps = tuple(
        r.text for r in pir.required_external_capabilities if r.strength == "mandatory"
    )
    unmet_caps = tuple(
        cap
        for cap in mandatory_caps
        if not _capability_satisfied(cap, available_capabilities)
    )
    missing_mandatory_inputs = tuple(
        inp.text
        for inp in pir.input_requirements
        if inp.availability != "provided" and inp.strength == "mandatory"
    )

    return TaskFeatures(
        task_category=pir.task_category,
        task_complexity=pir.task_complexity,
        has_primary_objective=pir.primary_objective is not None,
        objective_count=obj_count,
        objective_relationships=obj_rel,
        sequential_dependencies=seq_assessment,
        decomposability=decomp_assessment,
        reasoning_requirements=reason_assessment,
        creativity_requirements=creative_assessment,
        evidence_requirements=evidence_assessment,
        external_knowledge_requirements=ext_assessment,
        structured_output_requirements=struct_assessment,
        verification_requirements=verif_assessment,
        verification_is_mandatory=verif_mandatory,
        verification_obligations=obligations,
        model_verification_required=model_required,
        unresolved_verification=tuple(unresolved),
        raw_constraint_count=len(all_explicit),
        raw_mandatory_constraint_count=sum(
            r.strength == "mandatory" for r in all_explicit
        ),
        distinct_constraint_count=len(mandatory_constraints)
        + len(preference_constraints),
        external_verification_required=external_verif_required,
        objective_answer_comparability=comp_assessment,
        available_examples=examples_assessment,
        has_negative_constraints=has_negative_constraints,
        mandatory_constraints=mandatory_constraints,
        preference_constraints=preference_constraints,
        mandatory_constraint_count=len(mandatory_constraints),
        preference_constraint_count=len(preference_constraints),
        blocking_ambiguities=blocking_ambs,
        non_blocking_ambiguities=non_blocking_ambs,
        contradictions=contradictions,
        execution_budget_items=budget_items,
        has_explicit_budget_preference=has_explicit_budget,
        required_capabilities=required_caps,
        mandatory_required_capabilities=mandatory_caps,
        available_capabilities=available_capabilities,
        unmet_required_capabilities=unmet_caps,
        missing_mandatory_inputs=missing_mandatory_inputs,
    )
