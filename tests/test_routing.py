import json
from pathlib import Path

import httpx
import pytest

from promptcompiler.api import create_app
from promptcompiler.pir import PIR, Category, Complexity
from promptcompiler.routing import (
    DEFAULT_TECHNIQUES,
    ApplicabilityStatus,
    ExecutionKind,
    ImplementationStatus,
    RoutingConfig,
    RoutingStatus,
    StrategyPlan,
    TechniqueDefinition,
    TechniqueId,
    TechniqueRegistry,
    default_registry,
    evaluate_applicability,
    extract_features,
    route_strategy,
)


def _pir(instruction: str, **overrides: object) -> PIR:
    base: dict[str, object] = {
        "schema_version": "1.0",
        "original_instruction": instruction,
        "primary_objective": {
            "text": instruction,
            "source": "explicit",
            "strength": "mandatory",
            "rationale": None,
        },
        "secondary_objectives": [],
        "instructions": [],
        "task_category": "writing",
        "task_complexity": "simple",
        "input_requirements": [],
        "available_context": [],
        "explicit_constraints": [],
        "inferred_constraints": [],
        "output_requirements": [],
        "success_criteria": [],
        "ambiguities": [],
        "contradictions": [],
        "assumptions": [],
        "verification_requirements": [],
        "required_external_capabilities": [],
        "execution_budget_preferences": [],
    }
    base.update(overrides)
    return PIR.model_validate_json(json.dumps(base))


def test_registry_validation_and_unique_ids() -> None:
    registry = default_registry()
    assert len(registry) == 9
    for item in registry.all():
        assert item.implementation_status == ImplementationStatus.IMPLEMENTED_INDIVIDUAL
        assert item.known_limitations
    single_prompt = [
        t
        for t in registry.all()
        if t.execution_kind == ExecutionKind.SINGLE_PROMPT_TRANSFORMATION
    ]
    multi_stage = [
        t
        for t in registry.all()
        if t.execution_kind == ExecutionKind.MULTI_STAGE_METHODOLOGY
    ]
    # Reconciled in M3: meta_prompting is a 2-stage model-assisted methodology (3 single-prompt, 6 multi-stage)
    assert len(single_prompt) == 3 and len(multi_stage) == 6

    # Duplicate ID rejected
    dup = DEFAULT_TECHNIQUES[0]
    with pytest.raises(ValueError, match="Duplicate technique id"):
        TechniqueRegistry((dup, dup))


def test_dependency_cycle_detection() -> None:
    a = DEFAULT_TECHNIQUES[0].model_copy(
        update={
            "id": TechniqueId.META_PROMPTING,
            "incompatible_with": (),
            "dependencies": (TechniqueId.CONTRASTIVE_PROMPTING,),
        }
    )
    b = DEFAULT_TECHNIQUES[3].model_copy(
        update={
            "id": TechniqueId.CONTRASTIVE_PROMPTING,
            "incompatible_with": (),
            "dependencies": (TechniqueId.META_PROMPTING,),
        }
    )
    with pytest.raises(ValueError, match="Dependency cycle detected"):
        TechniqueRegistry((a, b))

    # Self-dependency rejected
    self_dep = DEFAULT_TECHNIQUES[1].model_copy(
        update={"dependencies": (TechniqueId.META_PROMPTING,)}
    )
    with pytest.raises(ValueError, match="Self-dependency"):
        TechniqueRegistry((self_dep,))


def test_feature_extraction_and_unknown_handling() -> None:
    pir = _pir(
        "Do something",
        task_category=Category.UNKNOWN.value,
        task_complexity=Complexity.UNKNOWN.value,
        ambiguities=[
            {
                "category": "undefined_output_format",
                "detail": "Format unspecified",
                "blocking": False,
                "question": None,
            }
        ],
    )
    features = extract_features(pir)
    assert features.decomposability.value == "unknown"
    assert features.reasoning_requirements.value == "unknown"
    assert features.creativity_requirements.value == "unknown"
    assert features.structured_output_requirements.value == "unknown"
    assert features.objective_answer_comparability.value == "unknown"
    assert features.available_examples.value == "no"


def test_feature_distinguishes_explicit_vs_inferred() -> None:
    pir = _pir(
        "Write an API specification in JSON",
        task_category="software_engineering",
        task_complexity="moderate",
        output_requirements=[
            {
                "text": "JSON",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
        verification_requirements=[
            {
                "text": "Validate schema fields",
                "source": "inferred",
                "strength": "preference",
                "rationale": "JSON format requested",
            }
        ],
    )
    features = extract_features(pir)
    assert features.structured_output_requirements.value == "yes"
    assert features.structured_output_requirements.source == "explicit"
    assert features.verification_requirements.value == "yes"
    assert features.verification_requirements.source == "inferred"
    assert features.verification_is_mandatory is False


def test_technique_applicability_rules_independently() -> None:
    registry = default_registry()
    cfg = RoutingConfig(max_candidate_generations=3, max_refinement_iterations=2)

    # Creative video prompt: Self-Consistency must be EXCLUDED; Meta + Self-Refine APPLICABLE
    creative_pir = _pir(
        "Storyboard a 30-second vertical 9:16 clip with warm tungsten lighting.",
        primary_objective={
            "text": "Storyboard a 30-second vertical 9:16 clip",
            "source": "explicit",
            "strength": "mandatory",
            "rationale": None,
        },
        task_category="creative_video",
        task_complexity="moderate",
        explicit_constraints=[
            {
                "text": "30-second",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            {
                "text": "vertical 9:16",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
        ],
    )
    feats = extract_features(creative_pir)
    app = {
        r.technique_id: r
        for r in evaluate_applicability(registry, creative_pir, feats, cfg)
    }
    assert app[TechniqueId.SELF_CONSISTENCY].status == ApplicabilityStatus.EXCLUDED
    assert (
        app[TechniqueId.DYNAMIC_FEW_SHOT].status
        == ApplicabilityStatus.BLOCKED_PREREQUISITE
    )
    assert app[TechniqueId.META_PROMPTING].status == ApplicabilityStatus.APPLICABLE
    assert app[TechniqueId.SELF_REFINE].status == ApplicabilityStatus.APPLICABLE

    # External CoVe blocked without retrieval capability, applicable with web_search
    research_pir = _pir(
        "Compare current prices from two retailers with sources.",
        task_category="research",
        task_complexity="moderate",
        required_external_capabilities=[
            {
                "text": "Access current price listings",
                "source": "inferred",
                "strength": "mandatory",
                "rationale": "Current prices required",
            }
        ],
    )
    feats_no_cap = extract_features(research_pir, ())
    app_no_cap = {
        r.technique_id: r
        for r in evaluate_applicability(registry, research_pir, feats_no_cap, cfg)
    }
    assert (
        app_no_cap[TechniqueId.CHAIN_OF_VERIFICATION].status
        == ApplicabilityStatus.BLOCKED_PREREQUISITE
    )

    feats_with_cap = extract_features(research_pir, ("web_search",))
    app_with_cap = {
        r.technique_id: r
        for r in evaluate_applicability(
            registry,
            research_pir,
            feats_with_cap,
            RoutingConfig(available_capabilities=("web_search",)),
        )
    }
    assert (
        app_with_cap[TechniqueId.CHAIN_OF_VERIFICATION].status
        == ApplicabilityStatus.APPLICABLE
    )
    assert (
        "external_retrieval_verification"
        in app_with_cap[TechniqueId.CHAIN_OF_VERIFICATION].matched_conditions
    )


def test_simple_task_and_same_category_adaptive_routing() -> None:
    simple_sw = _pir(
        "Reverse a list in Python.",
        task_category="software_engineering",
        task_complexity="simple",
    )
    complex_sw = _pir(
        "Implement a Python rate limiter using only the standard library; must finish within 5 ms and never drop burst tokens silently.",
        primary_objective={
            "text": "Implement a Python rate limiter",
            "source": "explicit",
            "strength": "mandatory",
            "rationale": None,
        },
        task_category="software_engineering",
        task_complexity="complex",
        explicit_constraints=[
            {
                "text": "using only the standard library",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            {
                "text": "within 5 ms",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            {
                "text": "never drop burst tokens silently",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
        ],
    )
    plan_simple = route_strategy(simple_sw)
    plan_complex = route_strategy(complex_sw)
    assert plan_simple.routing_status == RoutingStatus.READY
    assert plan_simple.selected_techniques == (TechniqueId.DIRECT_PROMPTING,)
    assert plan_complex.routing_status == RoutingStatus.READY
    assert TechniqueId.DIRECT_PROMPTING not in plan_complex.selected_techniques
    assert TechniqueId.PLAN_AND_SOLVE in plan_complex.selected_techniques
    assert TechniqueId.CONTRASTIVE_PROMPTING in plan_complex.selected_techniques


def test_compatibility_and_no_redundant_decomposition() -> None:
    seq_pir = _pir(
        "First derive recurrence, then solve T(1024), and finally compare bounds.",
        instructions=[
            {
                "text": "First derive recurrence",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            {
                "text": "then solve T(1024)",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            {
                "text": "finally compare bounds",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
        ],
        task_category="analysis",
        task_complexity="complex",
    )
    plan = route_strategy(
        seq_pir, RoutingConfig(max_model_calls=12, max_estimated_tokens=40000)
    )
    assert plan.routing_status == RoutingStatus.READY
    assert TechniqueId.LEAST_TO_MOST in plan.selected_techniques
    assert TechniqueId.PLAN_AND_SOLVE not in plan.selected_techniques
    assert any(
        ex.technique_id == TechniqueId.PLAN_AND_SOLVE for ex in plan.excluded_techniques
    )


def test_deterministic_selection_and_serialization() -> None:
    pir = _pir(
        "Explain how TLS works.",
        task_category="writing",
        task_complexity="simple",
    )
    cfg = RoutingConfig()
    plan1 = route_strategy(pir, cfg)
    plan2 = route_strategy(pir, cfg)
    assert plan1 == plan2
    roundtrip = StrategyPlan.model_validate_json(plan1.model_dump_json())
    assert roundtrip == plan1


def test_shared_stage_accounting_and_budget_inclusion() -> None:
    pir = _pir(
        'Extract vendor into JSON using example: \'A 10\' -> {"v":"A"}.',
        primary_objective={
            "text": "Extract vendor into JSON",
            "source": "explicit",
            "strength": "mandatory",
            "rationale": None,
        },
        available_context=['example: \'A 10\' -> {"v":"A"}.'],
        output_requirements=[
            {
                "text": "JSON",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    plan_with_analysis = route_strategy(
        pir, RoutingConfig(include_analysis_in_budget=True, max_model_calls=4)
    )
    plan_without_analysis = route_strategy(
        pir, RoutingConfig(include_analysis_in_budget=False, max_model_calls=4)
    )
    # Single shared generation stage combines Direct + Dynamic Few-Shot + Contrastive
    assert len(plan_with_analysis.proposed_stages) == 1
    assert (
        TechniqueId.DYNAMIC_FEW_SHOT
        in plan_with_analysis.proposed_stages[0].shared_with_techniques
    )
    assert plan_with_analysis.expected_model_call_range == (2, 2)  # 1 analysis + 1 exec
    assert plan_without_analysis.expected_model_call_range == (1, 1)  # 1 exec only


def test_mandatory_verification_preserved_or_infeasible() -> None:
    pir = _pir(
        "Audit this protocol and verify every security invariant.",
        task_category="analysis",
        task_complexity="complex",
        verification_requirements=[
            {
                "text": "verify every security invariant",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    # Budget max_model_calls=2 leaves only 1 call after analysis -> cannot run CoVe
    tight_plan = route_strategy(
        pir, RoutingConfig(max_model_calls=2, include_analysis_in_budget=True)
    )
    assert tight_plan.routing_status == RoutingStatus.INFEASIBLE
    assert tight_plan.budget_feasible is False
    assert tight_plan.proposed_stages == ()

    # Sufficient budget preserves Chain-of-Verification
    ok_plan = route_strategy(
        pir, RoutingConfig(max_model_calls=10, max_estimated_tokens=30000)
    )
    assert ok_plan.routing_status == RoutingStatus.READY
    assert TechniqueId.CHAIN_OF_VERIFICATION in ok_plan.selected_techniques


def test_clarification_gating_prevents_planning() -> None:
    blocked_pir = _pir(
        "Debug the attached script",
        task_category="software_engineering",
        input_requirements=[
            {
                "text": "attached script",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
                "availability": "missing",
            }
        ],
        ambiguities=[
            {
                "category": "missing_context",
                "detail": "Script missing",
                "blocking": True,
                "question": "Please paste the script.",
            }
        ],
    )
    plan = route_strategy(blocked_pir)
    assert plan.routing_status == RoutingStatus.CLARIFICATION_REQUIRED
    assert plan.clarification_required is True
    assert plan.clarification_questions == ("Please paste the script.",)
    assert plan.selected_techniques == ()
    assert plan.proposed_stages == ()


async def test_api_routing_endpoints_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(None)), base_url="http://test"
    ) as client:
        tech_resp = await client.get("/api/v1/techniques")
        assert tech_resp.status_code == 200
        tech_body = tech_resp.json()
        assert tech_body["executable"] is False
        assert len(tech_body["techniques"]) == 9
        for item in tech_body["techniques"]:
            TechniqueDefinition.model_validate_json(json.dumps(item))

        pir = _pir("Write a thank-you note.")
        route_resp = await client.post(
            "/api/v1/route",
            json={
                "pir": pir.model_dump(mode="json"),
                "config": RoutingConfig().model_dump(mode="json"),
            },
        )
        assert route_resp.status_code == 200
        plan = StrategyPlan.model_validate_json(route_resp.content)
        assert plan.routing_status == RoutingStatus.READY
        assert plan.selected_techniques == (TechniqueId.DIRECT_PROMPTING,)

        # Invalid body returns 422 cleanly without touching Groq
        bad_resp = await client.post("/api/v1/route", json={"pir": {}})
        assert bad_resp.status_code == 422


def test_routing_benchmark_21_cases() -> None:
    raw = json.loads(
        Path("experiments/datasets/routing_benchmark_v1.json").read_text(
            encoding="utf-8"
        )
    )
    cases = raw["cases"]
    assert len(cases) >= 20

    for case in cases:
        pir = PIR.model_validate_json(json.dumps(case["pir"]))
        cfg = RoutingConfig.model_validate_json(json.dumps(case["config"]))
        plan = route_strategy(pir, cfg)
        assert plan.routing_status.value == case["expected_status"], case["id"]

        selected = [t.value for t in plan.selected_techniques]
        for req in case["required_techniques"]:
            assert req in selected, f"{case['id']}: missing {req} in {selected}"
        for prohib in case["prohibited_techniques"]:
            assert prohib not in selected, (
                f"{case['id']}: prohibited {prohib} in {selected}"
            )
        alt_sets = [set(alt) for alt in case["acceptable_alternative_sets"]]
        assert set(selected) in alt_sets, (
            f"{case['id']}: {selected} not in acceptable alternatives {alt_sets}"
        )
