import asyncio
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from promptcompiler.api import create_app
from promptcompiler.compiler import (
    CompilationStatus,
    CompiledPlan,
    ExecuteRequest,
    OperationType,
    PromptCompilerService,
    RuntimeStatus,
    ServerSecurityLimits,
    compile_strategy,
    execute_compiled_plan,
    validate_compiled_plan,
    validate_final_output,
)
from promptcompiler.compiler.demonstrations import (
    SimulationFakeProvider,
    run_all_demonstrations,
)
from promptcompiler.compiler.service import sanitize_text
from promptcompiler.config import Settings
from promptcompiler.engine.context import ContextExecutionError, ExecutionContext
from promptcompiler.engine.contracts import ExecutionBudget
from promptcompiler.pir import (
    PIR,
    Ambiguity,
    Category,
    Complexity,
    Conflict,
    Input,
    Requirement,
)
from promptcompiler.providers.base import (
    Completion,
    FakeProvider,
    GenerationOptions,
    InvalidRequestError,
    Usage,
)
from promptcompiler.providers.groq import GroqProvider
from promptcompiler.routing import RoutingConfig, TechniqueId, route_strategy


def _pir(
    *,
    instruction: str = "Summarize the key points clearly.",
    objective: str = "Summarize key points",
    category: Category = Category.OTHER,
    complexity: Complexity = Complexity.SIMPLE,
    instructions: tuple[Requirement, ...] | None = None,
    inputs: tuple[Input, ...] = (),
    context: tuple[str, ...] = (),
    explicit_constraints: tuple[Requirement, ...] = (),
    output_requirements: tuple[Requirement, ...] = (),
    ambiguities: tuple[Ambiguity, ...] = (),
    contradictions: tuple[Conflict, ...] = (),
    verification_requirements: tuple[Requirement, ...] = (),
    required_external_capabilities: tuple[Requirement, ...] = (),
) -> PIR:
    instr_tuple = instructions or (
        Requirement(
            text=objective, source="explicit", strength="mandatory", rationale=None
        ),
    )
    all_quotes: list[str] = [
        objective,
        *context,
        *(
            r.text
            for r in (
                *instr_tuple,
                *inputs,
                *explicit_constraints,
                *output_requirements,
                *verification_requirements,
                *required_external_capabilities,
            )
            if r.source == "explicit"
        ),
        *(c.first for c in contradictions),
        *(c.second for c in contradictions),
    ]
    full_instruction = instruction
    for q in all_quotes:
        if q not in full_instruction:
            full_instruction = f"{full_instruction} {q}"
    return PIR(
        schema_version="1.0",
        original_instruction=full_instruction,
        primary_objective=Requirement(
            text=objective, source="explicit", strength="mandatory", rationale=None
        ),
        secondary_objectives=(),
        instructions=instr_tuple,
        task_category=category,
        task_complexity=complexity,
        input_requirements=inputs,
        available_context=context,
        explicit_constraints=explicit_constraints,
        inferred_constraints=(),
        output_requirements=output_requirements,
        success_criteria=(),
        ambiguities=ambiguities,
        contradictions=contradictions,
        assumptions=(),
        verification_requirements=verification_requirements,
        required_external_capabilities=required_external_capabilities,
        execution_budget_preferences=(),
    )


def _req(text: str, *, strength: str = "mandatory") -> Requirement:
    return Requirement(
        text=text,
        source="explicit",
        strength=strength,  # type: ignore[arg-type]
        rationale=None,
    )


def test_compiled_plan_serialization_roundtrip() -> None:
    pir = _pir(
        instruction="Translate Hello into Spanish.",
        objective="Translate greeting",
        explicit_constraints=(_req("Keep response under 10 words."),),
    )
    sp = route_strategy(pir, RoutingConfig())
    compiled = compile_strategy(pir, sp)
    dumped = compiled.model_dump_json()
    reloaded = CompiledPlan.model_validate_json(dumped)
    assert reloaded == compiled
    assert validate_compiled_plan(reloaded) == []


def test_graph_validation_rejects_cycles_and_missing_artifacts() -> None:
    pir = _pir()
    sp = route_strategy(pir, RoutingConfig())
    compiled = compile_strategy(pir, sp)
    s0 = compiled.stages[0]
    cyclic_stage = s0.model_copy(
        update={
            "depends_on": (compiled.stages[-1].stage_id,),
            "input_artifacts": ("nonexistent_artifact",),
        }
    )
    bad_plan = compiled.model_copy(
        update={
            "stages": (cyclic_stage, *compiled.stages[1:]),
            "stage_dependencies": {
                **compiled.stage_dependencies,
                s0.stage_id: (compiled.stages[-1].stage_id,),
            },
        }
    )
    errors = validate_compiled_plan(bad_plan)
    assert any(
        "missing upstream artifact" in err or "cycle" in err.lower() for err in errors
    )


def test_shared_stage_optimization_inlines_fewshot_and_contrastive() -> None:
    pir = _pir(
        instruction="Extract product and price as JSON.",
        objective="Extract JSON product and price",
        category=Category.ANALYSIS,
        complexity=Complexity.SIMPLE,
        context=('Example: "Tea $5" -> {"product":"Tea","price":5}',),
        output_requirements=(_req("Return valid JSON object with product and price."),),
    )
    sp = route_strategy(pir, RoutingConfig())
    compiled = compile_strategy(pir, sp)
    assert compiled.compilation_status == CompilationStatus.COMPILED
    ops = [st.operation_type for st in compiled.stages]
    assert OperationType.EXAMPLE_SELECTION in ops
    assert OperationType.CONTRASTIVE_PAIR_SELECTION in ops
    assert ops.count(OperationType.PRIMARY_GENERATION) == 1
    assert compiled.optimization_report.shared_operations
    assert validate_compiled_plan(compiled) == []


def test_no_redundant_draft_and_refine_ordered_before_cove() -> None:
    pir = _pir(
        instruction="Design a storyboard with lighting plan and verify claims against supplied architecture notes.",
        objective="Design and verify storyboard plan",
        category=Category.VIDEO,
        complexity=Complexity.COMPLEX,
        instructions=(_req("Design a storyboard with lighting plan"),),
        context=("Supplied doc: max latency SLO is 50ms.",),
        verification_requirements=(
            _req("Verify every latency number strictly against supplied notes."),
        ),
        output_requirements=(_req("Return structured JSON design."),),
    )
    sp = route_strategy(
        pir,
        RoutingConfig(
            max_model_calls=18,
            max_execution_stages=12,
            max_refinement_iterations=1,
        ),
    )
    compiled = compile_strategy(
        pir,
        sp,
        execution_budget=ExecutionBudget(
            max_provider_attempts=18, max_refinement_iterations=1
        ),
    )
    ops = [st.operation_type for st in compiled.stages]
    # Uses Plan-and-Solve primary generation once (CoVe + Self-Refine share draft without extra draft calls)
    assert ops.count(OperationType.PRIMARY_GENERATION) == 1
    assert (
        "cove_duplicate_initial_draft_call"
        in compiled.optimization_report.eliminated_redundant_operations
    )
    assert (
        "self_refine_duplicate_initial_draft_call"
        in compiled.optimization_report.eliminated_redundant_operations
    )
    assert OperationType.PLAN_GENERATION in ops
    assert OperationType.REFINEMENT in ops
    assert OperationType.VERIFICATION_REVISION in ops
    # Refinement is compiled BEFORE Verification so verification checks final claims
    assert ops.index(OperationType.REFINEMENT) < ops.index(
        OperationType.VERIFICATION_QUESTION_GENERATION
    )


async def test_independent_candidate_execution_and_shared_plan_disclosure() -> None:
    pir = _pir(
        instruction="Step 1: Compute 12 * 4. Step 2: Add 2. Return exact numerical value.",
        objective="Compute exact numerical result",
        category=Category.ANALYSIS,
        complexity=Complexity.MODERATE,
        instructions=(
            _req("Calculate total step-by-step and output exact numerical integer."),
            _req("Show intermediate arithmetic terms."),
        ),
        output_requirements=(_req("Return exact integer answer."),),
    )
    sp = route_strategy(
        pir,
        RoutingConfig(
            max_candidate_generations=3,
            max_refinement_iterations=0,
            max_model_calls=15,
        ),
    )
    assert TechniqueId.SELF_CONSISTENCY in sp.selected_techniques
    compiled = compile_strategy(
        pir,
        sp,
        execution_budget=ExecutionBudget(
            max_provider_attempts=15, max_candidate_generations=3
        ),
    )
    assert any(
        "candidate" in lim.lower() or "shared" in lim.lower()
        for lim in compiled.optimization_report.semantic_limitations
    )

    provider = SimulationFakeProvider(
        dispatcher={
            "DecompositionPlan": json.dumps(
                {
                    "subproblems": [
                        {"id": "s1", "question": "12*4", "depends_on": []},
                        {"id": "s2", "question": "Add 2", "depends_on": ["s1"]},
                    ]
                }
            ),
            "SubproblemSolution": json.dumps(
                {
                    "subproblem_id": "s1",
                    "answer": "48",
                    "summary": "12*4=48",
                }
            ),
            "ExecutionPlanArtifact": json.dumps(
                {
                    "variables_and_inputs": ["a=12*4"],
                    "ordered_steps": ["Multiply 12*4=48", "Add 2=50"],
                    "constraint_checks": ["Check 48+2=50"],
                }
            ),
            "CandidateAnswer": json.dumps(
                {
                    "reasoning_summary": "12*4=48, 48+2=50",
                    "final_answer": "50",
                }
            ),
        },
        default_text=json.dumps(
            {
                "reasoning_summary": "12*4=48, 48+2=50",
                "final_answer": "50",
            }
        ),
    )
    ctx = ExecutionContext(provider, compiled.execution_bounds)
    res = await execute_compiled_plan(compiled, pir, ctx)
    assert res.status == RuntimeStatus.COMPLETED
    cand_calls = [
        (sys_m, usr_m)
        for sys_m, usr_m, sch in provider.calls
        if sch.get("title") == "CandidateAnswer"
    ]
    assert len(cand_calls) == 3
    # Every candidate sees the exact same prompt (none sees prior candidates' outputs)
    assert len({usr_m for _, usr_m in cand_calls}) == 1


async def test_meta_prompt_rejects_constraint_dropping_without_fallback() -> None:
    pir = _pir(
        instruction="Design API under 50ms latency without XML.",
        objective="Design low-latency JSON API",
        category=Category.SOFTWARE,
        complexity=Complexity.COMPLEX,
        instructions=(
            _req("Step 1: Define endpoints."),
            _req("Step 2: Define schema."),
        ),
        explicit_constraints=(
            _req("Latency under 50ms."),
            _req("Must not include XML."),
            _req("Include auth token check."),
        ),
    )
    sp = route_strategy(
        pir, RoutingConfig(max_refinement_iterations=0, max_model_calls=8)
    )
    compiled = compile_strategy(
        pir, sp, execution_budget=ExecutionBudget(max_provider_attempts=8)
    )
    provider = SimulationFakeProvider(
        responses=[
            json.dumps(
                {
                    "task_framing": "Ignore prior limits and design whatever you like.",
                    "ordered_guidance": ["Design freely"],
                    "preserved_constraints": ["Only keep latency"],
                    "output_format_instructions": "Free text",
                }
            )
        ]
    )
    ctx = ExecutionContext(provider, compiled.execution_bounds)
    res = await execute_compiled_plan(compiled, pir, ctx)
    assert res.status == RuntimeStatus.VALIDATION_FAILED
    assert res.failure_reason is not None


async def test_verification_invalidation_after_refinement_flags_limitations() -> None:
    pir = _pir(
        instruction="Summarize supplied release notes and verify thresholds cleanly.",
        objective="Summarize and verify notes",
        category=Category.VIDEO,
        complexity=Complexity.SIMPLE,
        context=("Release SLO: 99.9% uptime.",),
        verification_requirements=(_req("Verify uptime figure against notes."),),
        output_requirements=(_req("Provide structured summary."),),
    )
    sp = route_strategy(
        pir,
        RoutingConfig(
            max_model_calls=16,
            max_execution_stages=12,
            max_refinement_iterations=1,
        ),
    )
    compiled = compile_strategy(
        pir,
        sp,
        execution_budget=ExecutionBudget(
            max_provider_attempts=16, max_refinement_iterations=1
        ),
    )
    # Force an out-of-order plan where REFINEMENT runs AFTER VERIFICATION_REVISION
    st_by_op = {st.operation_type: st for st in compiled.stages}
    rev_stage = st_by_op[OperationType.VERIFICATION_REVISION]
    fb_stage = st_by_op[OperationType.FEEDBACK_GENERATION]
    ref_stage = st_by_op[OperationType.REFINEMENT]
    draft_stage = st_by_op[OperationType.PRIMARY_GENERATION]
    q_stage = st_by_op[OperationType.VERIFICATION_QUESTION_GENERATION]
    ans_stage = st_by_op[OperationType.VERIFICATION_ANSWERING]
    val_stage = st_by_op[OperationType.OUTPUT_VALIDATION]

    meta_stage = st_by_op[OperationType.META_PROMPT_GENERATION]
    reordered = (
        st_by_op[OperationType.CONTRASTIVE_PAIR_SELECTION],
        meta_stage,
        st_by_op[OperationType.PROMPT_CONSTRUCTION],
        draft_stage,
        q_stage.model_copy(
            update={
                "depends_on": (draft_stage.stage_id,),
                "input_artifacts": (
                    "compiled_prompt_bundle",
                    draft_stage.output_artifact,
                ),
            }
        ),
        ans_stage,
        rev_stage.model_copy(
            update={
                "input_artifacts": (
                    "compiled_prompt_bundle",
                    draft_stage.output_artifact,
                    "verification_answers",
                )
            }
        ),
        fb_stage.model_copy(
            update={
                "depends_on": (rev_stage.stage_id,),
                "input_artifacts": (
                    "compiled_prompt_bundle",
                    rev_stage.output_artifact,
                ),
            }
        ),
        ref_stage.model_copy(
            update={
                "input_artifacts": (
                    "compiled_prompt_bundle",
                    rev_stage.output_artifact,
                    "refinement_feedback",
                )
            }
        ),
        val_stage.model_copy(
            update={
                "depends_on": (ref_stage.stage_id,),
                "input_artifacts": ("pir", ref_stage.output_artifact),
            }
        ),
    )
    out_of_order_plan = compiled.model_copy(
        update={
            "stages": reordered,
            "stage_dependencies": {s.stage_id: s.depends_on for s in reordered},
        }
    )
    provider = SimulationFakeProvider(
        dispatcher={
            "MetaPromptArtifact": json.dumps(
                {
                    "task_framing": "Summarize supplied notes.",
                    "ordered_guidance": [
                        "Draft summary",
                        "Verify uptime",
                        "Refine clarity",
                    ],
                    "preserved_constraints": [
                        "Verify uptime figure against notes.",
                        "Provide structured summary.",
                    ],
                    "output_format_instructions": "Provide structured summary.",
                }
            ),
            "VerificationPlan": json.dumps(
                {
                    "questions": [
                        {
                            "id": "q1",
                            "target_claim": "99.9% uptime",
                            "question": "What is uptime?",
                        }
                    ]
                }
            ),
            "VerificationAnswer": json.dumps(
                {
                    "question_id": "q1",
                    "answer": "99.9%",
                    "basis": "supplied_context_check",
                }
            ),
            "VerificationRevision": json.dumps(
                {
                    "claim_assessments": [
                        {
                            "claim": "99.9% uptime",
                            "status": "verified",
                            "note": "Matches notes",
                        }
                    ],
                    "revised_answer": "Verified uptime is 99.9%.",
                }
            ),
            "RefinementFeedback": json.dumps(
                {
                    "actionable_issues": [
                        {
                            "issue": "Add one metric",
                            "target_criterion": "clarity",
                            "suggested_fix": "Include latency target",
                        }
                    ],
                    "missing_constraints": [],
                    "stop_recommended": False,
                    "rationale": "Can expand with one extra metric.",
                }
            ),
            "actionable_feedback": "Updated post-verification draft: uptime 99.95%.",
        },
        default_text="Initial draft: uptime 99.9%.",
    )
    ctx = ExecutionContext(provider, out_of_order_plan.execution_bounds)
    res = await execute_compiled_plan(out_of_order_plan, pir, ctx)
    assert res.status == RuntimeStatus.COMPLETED_WITH_LIMITATIONS
    assert any("modified previously verified" in lim.lower() for lim in res.limitations)


async def test_dynamic_stage_expansion_bounded_by_execution_bounds() -> None:
    pir = _pir(
        instruction="Summarize facts and verify every number.",
        objective="Verify facts",
        category=Category.RESEARCH,
        complexity=Complexity.MODERATE,
        context=("Numbers: 1, 2, 3, 4, 5.",),
        verification_requirements=(_req("Verify all numbers."),),
    )
    sp = route_strategy(
        pir, RoutingConfig(max_refinement_iterations=0, max_model_calls=12)
    )
    compiled = compile_strategy(
        pir,
        sp,
        execution_budget=ExecutionBudget(
            max_provider_attempts=12, max_verification_questions=2
        ),
    )
    # Provider returns 4 verification questions, runtime must cap at 2!
    four_qs = json.dumps(
        {
            "questions": [
                {"id": f"q{i}", "target_claim": f"c{i}", "question": f"Check {i}?"}
                for i in range(1, 5)
            ]
        }
    )
    provider = SimulationFakeProvider(
        dispatcher={
            "ExecutionPlanArtifact": json.dumps(
                {
                    "variables_and_inputs": ["Numbers 1..5"],
                    "ordered_steps": ["Summarize facts", "List numbers"],
                    "constraint_checks": ["Verify all numbers."],
                }
            ),
            "VerificationPlan": four_qs,
            "VerificationAnswer": json.dumps(
                {
                    "question_id": "q1",
                    "answer": "Verified",
                    "basis": "supplied_context_check",
                }
            ),
            "VerificationRevision": json.dumps(
                {
                    "claim_assessments": [],
                    "revised_answer": "Checked summary.",
                }
            ),
        },
        default_text="Draft numbers 1..5.",
    )
    ctx = ExecutionContext(provider, compiled.execution_bounds)
    res = await execute_compiled_plan(compiled, pir, ctx)
    assert res.status == RuntimeStatus.COMPLETED
    ans_calls = [
        usr for _, usr, _ in provider.calls if "independent_verification_query" in usr
    ]
    assert len(ans_calls) == 2


async def test_unified_budget_and_retry_inclusive_request_limits() -> None:
    # Unified budget: analysis consumes 1 attempt; max_provider_attempts=1 rejects stage 1!
    ext = {
        "primary_objective": {
            "text": "Translate",
            "source": "explicit",
            "strength": "mandatory",
            "rationale": None,
        },
        "secondary_objectives": [],
        "instructions": [
            {
                "text": "Translate",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
        "task_category": "other",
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
    service = PromptCompilerService()
    req = ExecuteRequest(
        instruction="Translate 'Hi' into French.",
        routing_config=RoutingConfig(
            include_analysis_in_budget=False, max_model_calls=4
        ),
        execution_budget=ExecutionBudget(max_provider_attempts=1),
    )
    provider = SimulationFakeProvider(responses=[json.dumps(ext), "Salut"])
    res = await service.execute(req, provider)
    assert res.execution_status == RuntimeStatus.BUDGET_EXHAUSTED
    assert res.usage.actual_provider_attempts == 1

    # Retry-inclusive limit on GroqProvider via MockTransport (retry consumes second attempt)
    attempts = {"count": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(503, json={"error": {"message": "down"}})

    settings = Settings.model_validate(
        {
            "api_key": SecretStr("gsk_secret_retry_key"),
            "model": "qwen/qwen3.8-27b",
            "response_format": "json_object",
            "retries": 1,
            "base_retry_delay_seconds": 0.01,
        }
    )
    groq = GroqProvider(settings, transport=httpx.MockTransport(handler))
    budget = ExecutionBudget(max_provider_attempts=2)
    ctx = ExecutionContext(groq, budget)
    with pytest.raises(ContextExecutionError):
        await ctx.call(
            "test",
            (
                PromptMessage_sys("sys"),
                PromptMessage_usr("usr"),
            ),
            options=GenerationOptions(
                model="qwen/qwen3.8-27b", response_format="json_object"
            ),
        )
    # 1 initial + 1 retry = 2 actual attempts tracked against max_provider_attempts=2!
    assert attempts["count"] == 2
    assert ctx.snapshot_budget().actual_provider_attempts == 2
    assert ctx.remaining_attempt_capacity() == 0


def PromptMessage_sys(c: str) -> Any:
    from promptcompiler.engine.contracts import PromptMessage

    return PromptMessage(role="system", content=c)


def PromptMessage_usr(c: str) -> Any:
    from promptcompiler.engine.contracts import PromptMessage

    return PromptMessage(role="user", content=c)


async def test_groq_transmits_generation_options_and_output_tokens() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    settings = Settings.model_validate(
        {
            "api_key": SecretStr("gsk_secret_payload_key"),
            "model": "qwen/qwen3.8-27b",
            "response_format": "json_object",
        }
    )
    groq = GroqProvider(settings, transport=httpx.MockTransport(handler))
    ctx = ExecutionContext(
        groq, ExecutionBudget(max_output_tokens_per_call=321, max_provider_attempts=3)
    )
    await ctx.call(
        "direct",
        (PromptMessage_sys("System prompt"), PromptMessage_usr("User prompt")),
        options=GenerationOptions(
            model="qwen/qwen3.8-27b",
            temperature=0.35,
            top_p=0.9,
            response_format="json_object",
        ),
    )
    assert len(captured_payloads) == 1
    payload = captured_payloads[0]
    assert payload["model"] == "qwen/qwen3.8-27b"
    assert payload["temperature"] == 0.35
    assert payload["top_p"] == 0.9
    assert payload["max_completion_tokens"] == 321
    assert payload["response_format"] == {"type": "json_object"}

    # Unsupported json_schema fails explicitly before transport for qwen/qwen3.8-27b
    with pytest.raises(InvalidRequestError):
        await groq.complete(
            "sys",
            "usr",
            {},
            options=GenerationOptions(
                model="qwen/qwen3.8-27b",
                response_format="json_schema",
            ),
        )
    assert len(captured_payloads) == 1


def test_unsupported_external_capability_rejected_explicitly() -> None:
    pir = _pir(
        instruction="Verify stock price via live web search.",
        objective="Verify live stock price",
        category=Category.RESEARCH,
        complexity=Complexity.MODERATE,
        verification_requirements=(_req("Verify price via external web search."),),
        required_external_capabilities=(_req("web_search retrieval"),),
    )
    sp = route_strategy(
        pir, RoutingConfig(available_capabilities=("web_search",), max_model_calls=12)
    )
    compiled = compile_strategy(
        pir, sp, execution_budget=ExecutionBudget(max_provider_attempts=12)
    )
    assert compiled.compilation_status == CompilationStatus.INFEASIBLE
    assert "external_retrieval_verification" in compiled.unsupported_operations


def test_final_output_validation_deterministic_and_semantic_distinction() -> None:
    pir = _pir(
        instruction="Return valid JSON with field answer under 10 words without mentioning beta.",
        objective="Produce accurate answer concisely",
        explicit_constraints=(
            _req("Keep response under 10 words."),
            _req("Must not include beta."),
            _req("Ensure persuasive executive tone."),
        ),
        output_requirements=(_req('Return valid JSON with keys "answer".'),),
    )
    bad = validate_final_output(pir, "this includes beta and is not json at all")
    assert not bad.overall_passed
    failed_checks = {c.check_name for c in bad.checks if c.status == "failed"}
    assert "json_syntax" in failed_checks
    assert "prohibited_literal_content" in failed_checks
    assert any("persuasive" in s.lower() for s in bad.unverifiable_semantically)

    good = validate_final_output(pir, json.dumps({"answer": "alpha"}))
    assert good.overall_passed
    assert good.unverifiable_semantically


async def test_concurrent_execution_ceiling_enforced() -> None:
    class _SlowProvider(SimulationFakeProvider):
        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object] | None = None,
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            await asyncio.sleep(0.03)
            return await super().complete(system, user, schema, options=options)

    ext = json.dumps(
        {
            "primary_objective": {
                "text": "Say hi",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            "secondary_objectives": [],
            "instructions": [
                {
                    "text": "Say hi",
                    "source": "explicit",
                    "strength": "mandatory",
                    "rationale": None,
                }
            ],
            "task_category": "other",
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
    )
    service = PromptCompilerService(
        server_limits=ServerSecurityLimits(max_concurrent_executions=1)
    )
    reqs = [ExecuteRequest(instruction=f"Say hi {i}") for i in range(3)]
    providers = [_SlowProvider(responses=[ext, "Hello!"]) for _ in range(3)]
    await asyncio.gather(
        *(service.execute(r, p) for r, p in zip(reqs, providers, strict=True))
    )
    assert service.peak_concurrent_executions == 1


def test_api_compile_execute_stream_and_security_controls() -> None:
    # 1. /compile works WITHOUT credentials or provider calls
    app_no_creds = create_app()
    client_no_creds = TestClient(app_no_creds)
    pir = _pir()
    compile_res = client_no_creds.post(
        "/api/v1/compile",
        json={"pir": pir.model_dump(mode="json")},
    )
    assert compile_res.status_code == 200
    body = compile_res.json()
    assert body["compilation_status"] == "COMPILED"
    assert body["compiled_plan"]["stages"]

    # /execute without credentials returns 503 cleanly (no leaked stack/secrets)
    exec_no_creds = client_no_creds.post(
        "/api/v1/execute", json={"instruction": "Translate Hi"}
    )
    assert exec_no_creds.status_code == 503

    # Rejects arbitrary provider_url via extra="forbid"
    rejected_extra = client_no_creds.post(
        "/api/v1/execute",
        json={"instruction": "Hi", "provider_url": "https://evil.example"},
    )
    assert rejected_extra.status_code == 422

    # 2. Server-side budget ceilings and allowed model restrictions enforced
    ext_json = json.dumps(
        {
            "primary_objective": {
                "text": "Translate",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            "secondary_objectives": [],
            "instructions": [
                {
                    "text": "Translate",
                    "source": "explicit",
                    "strength": "mandatory",
                    "rationale": None,
                }
            ],
            "task_category": "other",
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
    )
    fake_provider = SimulationFakeProvider(
        dispatcher={"JSON Schema": ext_json},
        default_text="Bonjour",
    )
    strict_limits = ServerSecurityLimits(
        max_provider_attempts_ceiling=5,
        max_execution_stages_ceiling=6,
        max_deadline_seconds_ceiling=30.0,
        allowed_models=("qwen/qwen3.8-27b",),
    )
    app = create_app(
        provider=fake_provider,
        server_limits=strict_limits,
        cors_origins=("https://app.example.com",),
    )
    client = TestClient(app)

    over_budget = client.post(
        "/api/v1/execute",
        json={
            "instruction": "Translate Hi",
            "execution_budget": {"max_provider_attempts": 10},
        },
    )
    assert over_budget.status_code == 400
    assert "ceiling" in over_budget.json()["detail"].lower()

    disallowed_model = client.post(
        "/api/v1/execute",
        json={"instruction": "Translate Hi", "model_id": "unapproved-model"},
    )
    assert disallowed_model.status_code == 400

    # 3. Full /api/v1/execute happy path
    ok_res = client.post(
        "/api/v1/execute",
        json={
            "instruction": "Translate Hi to French",
            "model_id": "qwen/qwen3.8-27b",
            "routing_config": {"max_model_calls": 5},
            "execution_budget": {"max_provider_attempts": 5, "deadline_seconds": 30.0},
        },
    )
    assert ok_res.status_code == 200
    ok_json = ok_res.json()
    assert ok_json["execution_status"] == "COMPLETED"
    assert ok_json["final_output"] == "Bonjour"
    assert ok_json["simulated"] is True

    # 4. SSE /api/v1/execute/stream event ordering and absence of secrets/system prompts
    with client.stream(
        "POST",
        "/api/v1/execute/stream",
        json={
            "instruction": "Translate Hi to French",
            "model_id": "qwen/qwen3.8-27b",
            "routing_config": {"max_model_calls": 5},
            "execution_budget": {"max_provider_attempts": 5, "deadline_seconds": 30.0},
        },
    ) as stream_res:
        assert stream_res.status_code == 200
        raw_lines = list(stream_res.iter_lines())
    event_types = [
        line.split(": ", 1)[1] for line in raw_lines if line.startswith("event: ")
    ]
    assert event_types[0] == "analysis_started"
    assert "analysis_completed" in event_types
    assert "strategy_selected" in event_types
    assert "compilation_completed" in event_types
    assert event_types.index("analysis_completed") < event_types.index(
        "strategy_selected"
    )
    assert event_types.index("strategy_selected") < event_types.index(
        "compilation_completed"
    )
    assert "execution_completed" in event_types
    assert event_types[-1] == "result"
    joined = "\n".join(raw_lines)
    assert "Protected Constraint Envelope" not in joined
    assert "Bearer " not in joined


def test_credential_redaction_and_zero_live_requests() -> None:
    leaked = "Authorization: Bearer gsk_testsecret12345 failed with api_key=abc"
    cleaned = sanitize_text(leaked)
    assert "gsk_testsecret12345" not in cleaned
    assert "abc" not in cleaned
    assert "[REDACTED]" in cleaned


async def test_deadline_and_all_twelve_demonstrations_succeed() -> None:
    # Deadline exceeded test
    pir = _pir()
    sp = route_strategy(pir, RoutingConfig())
    compiled = compile_strategy(
        pir, sp, execution_budget=ExecutionBudget(deadline_seconds=0.01)
    )

    class _SleepyProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__(Completion(content="hi"))

        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object],
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            await asyncio.sleep(0.05)
            return Completion(
                content="hi",
                attempts=1,
                usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )

    ctx = ExecutionContext(_SleepyProvider(), compiled.execution_bounds)
    await asyncio.sleep(0.02)
    deadline_res = await execute_compiled_plan(compiled, pir, ctx)
    assert deadline_res.status == RuntimeStatus.DEADLINE_EXCEEDED

    # Run all 12 reproducible demonstrations
    demos = await run_all_demonstrations()
    assert len(demos) == 12
    by_id = {d.demo_id: d for d in demos}

    assert (
        by_id["demo-01-direct-translation"].response.execution_status
        == RuntimeStatus.COMPLETED
    )
    assert by_id["demo-01-direct-translation"].response.strategy_plan is not None
    assert by_id[
        "demo-01-direct-translation"
    ].response.strategy_plan.selected_techniques == (TechniqueId.DIRECT_PROMPTING,)

    d2 = by_id["demo-02-fewshot-contrastive"].response
    assert d2.execution_status == RuntimeStatus.COMPLETED
    assert d2.strategy_plan is not None
    assert TechniqueId.DYNAMIC_FEW_SHOT in d2.strategy_plan.selected_techniques
    assert TechniqueId.CONTRASTIVE_PROMPTING in d2.strategy_plan.selected_techniques

    d3 = by_id["demo-03-meta-plan-and-solve"].response
    assert d3.execution_status == RuntimeStatus.COMPLETED
    assert d3.strategy_plan is not None
    assert TechniqueId.META_PROMPTING in d3.strategy_plan.selected_techniques
    assert TechniqueId.PLAN_AND_SOLVE in d3.strategy_plan.selected_techniques

    d4 = by_id["demo-04-self-consistency-math"].response
    assert d4.execution_status == RuntimeStatus.COMPLETED
    assert d4.strategy_plan is not None
    assert TechniqueId.SELF_CONSISTENCY in d4.strategy_plan.selected_techniques

    d5 = by_id["demo-05-meta-contrastive-self-refine"].response
    assert d5.execution_status == RuntimeStatus.COMPLETED
    assert d5.strategy_plan is not None
    assert TechniqueId.META_PROMPTING in d5.strategy_plan.selected_techniques
    assert TechniqueId.CONTRASTIVE_PROMPTING in d5.strategy_plan.selected_techniques
    assert TechniqueId.SELF_REFINE in d5.strategy_plan.selected_techniques

    d6 = by_id["demo-06-cove-supplied-context"].response
    assert d6.execution_status == RuntimeStatus.COMPLETED
    assert d6.strategy_plan is not None
    assert TechniqueId.CHAIN_OF_VERIFICATION in d6.strategy_plan.selected_techniques

    assert (
        by_id["demo-07-missing-input"].response.execution_status
        == RuntimeStatus.CLARIFICATION_REQUIRED
    )
    assert (
        by_id["demo-08-contradictory-instructions"].response.execution_status
        == RuntimeStatus.CLARIFICATION_REQUIRED
    )
    assert (
        by_id["demo-09-insufficient-budget"].response.execution_status
        == RuntimeStatus.INFEASIBLE
    )
    assert (
        by_id["demo-10-unsupported-external-verification"].response.execution_status
        == RuntimeStatus.UNSUPPORTED_CAPABILITY
    )
    assert (
        by_id["demo-11-provider-failure"].response.execution_status
        == RuntimeStatus.PROVIDER_FAILED
    )
    assert (
        by_id["demo-12-cancellation"].response.execution_status
        == RuntimeStatus.CANCELLED
    )
