"""Essential tests for the simplified PromptCompiler engineer and run workflow."""

import asyncio
import json

import httpx
import pytest
from pydantic import SecretStr

from promptcompiler.api import create_app
from promptcompiler.compiler.plan import ServerSecurityLimits
from promptcompiler.config import Settings
from promptcompiler.engine.contracts import ExampleEntry
from promptcompiler.engineer import (
    EngineerRequest,
    EngineerResponse,
    RunRequest,
    RunResponse,
    analyze_lightweight,
    engineer_prompt,
    execute_engineered_run,
)
from promptcompiler.pir import Category
from promptcompiler.providers.base import (
    Completion,
    FakeProvider,
    GenerationOptions,
    ModelUnavailableError,
    Usage,
)
from promptcompiler.providers.groq import GroqProvider
from promptcompiler.routing.registry import TechniqueId


class _DispatchProvider(FakeProvider):
    """Deterministic multi-stage fake provider keyed by schema/system cues."""

    def __init__(self, dispatcher: dict[str, str], default_text: str) -> None:
        super().__init__(
            Completion(default_text, Usage(prompt_tokens=20, completion_tokens=15))
        )
        self._dispatcher = dispatcher
        self._default_text = default_text

    async def complete(
        self,
        system: str,
        user: str,
        schema: dict[str, object],
        *,
        options: GenerationOptions | None = None,
    ) -> Completion:
        combined = f"{system}\n{user}"
        reply = self._default_text
        for needle, payload in self._dispatcher.items():
            if needle in combined:
                reply = payload
                break
        self.result = Completion(reply, Usage(prompt_tokens=25, completion_tokens=18))
        return await super().complete(system, user, schema, options=options)


async def test_representative_prompt_engineering_paths_without_live_calls() -> None:
    # 1. Simple translation -> Direct Prompting (concise, no multi-stage bloat)
    trans = await engineer_prompt(
        EngineerRequest(prompt="Translate 'Good morning, how are you?' into Spanish.")
    )
    assert trans.task_category == Category.WRITING
    assert trans.selected_techniques == (TechniqueId.DIRECT_PROMPTING,)
    assert trans.engineered_prompt is not None
    assert "Spanish" in trans.engineered_prompt
    assert trans.execution_strategy and trans.execution_strategy.mode == "single_prompt"
    assert trans.expected_provider_calls == (1, 1)

    # 2. Already effective prompt -> concise direct framing without repeating raw prompt identically
    clear_prompt = (
        "Explain how HTTPS TLS handshakes protect data in two plain-English sentences."
    )
    effective = await engineer_prompt(EngineerRequest(prompt=clear_prompt))
    assert effective.selected_techniques == (TechniqueId.DIRECT_PROMPTING,)
    assert effective.engineered_prompt is not None
    assert clear_prompt in effective.engineered_prompt
    assert effective.engineered_prompt != clear_prompt

    # 3. Structured extraction -> Dynamic Few-Shot + Contrastive (demonstrations + negative contrast)
    extract = await engineer_prompt(
        EngineerRequest(
            prompt=(
                "Extract vendor_name, invoice_number, and total_eur as a raw JSON object "
                "with numeric total_eur and zero markdown fences from this note."
            ),
            context=("Northwind Freight issued invoice INV-4092 for 1280 EUR.",),
        )
    )
    assert extract.task_category == Category.ANALYSIS
    assert TechniqueId.DYNAMIC_FEW_SHOT in extract.selected_techniques
    assert TechniqueId.CONTRASTIVE_PROMPTING in extract.selected_techniques
    assert extract.engineered_prompt is not None
    assert "Reference Demonstrations:" in extract.engineered_prompt
    assert "Quality & Format Boundaries:" in extract.engineered_prompt
    assert "Northwind Freight" in extract.engineered_prompt

    # 4. Strict formatting without reasoning -> Contrastive Prompting (avoids CoVe over-engineering)
    strict_fmt = await engineer_prompt(
        EngineerRequest(
            prompt="Summarize the outage notes in 3 bullet points under 45 words without mentioning internal IDs."
        )
    )
    assert strict_fmt.selected_techniques == (TechniqueId.CONTRASTIVE_PROMPTING,)
    assert strict_fmt.engineered_prompt is not None
    assert "Avoid:" in strict_fmt.engineered_prompt

    # 5. Creative generation -> Self-Refine with honest unexecuted multi-stage blueprint
    creative = await engineer_prompt(
        EngineerRequest(
            prompt="Create a 30-second vertical 9:16 storyboard for an espresso ad with warm tungsten lighting."
        )
    )
    assert creative.task_category == Category.VIDEO
    assert creative.selected_techniques == (TechniqueId.SELF_REFINE,)
    assert creative.execution_strategy is not None
    assert creative.execution_strategy.mode == "multi_stage_execution"
    assert creative.execution_strategy.executed is False
    assert any("not execute" in lim.lower() for lim in creative.limitations)

    # 6. Multi-step sequential reasoning -> Least-to-Most problem decomposition
    seq = await engineer_prompt(
        EngineerRequest(
            prompt="First compute the subtotal for 3 items at $45 each, then apply a 12% discount to calculate the total."
        )
    )
    assert seq.selected_techniques == (TechniqueId.LEAST_TO_MOST,)
    assert seq.engineered_prompt is not None
    assert "Decomposition Guide:" in seq.engineered_prompt

    # 7. Complex planning -> Plan-and-Solve
    plan = await engineer_prompt(
        EngineerRequest(
            prompt="Design a fault-tolerant rate limiter and circuit-breaker rollout plan for a multi-region API gateway using stdlib only."
        )
    )
    assert plan.task_category == Category.SOFTWARE
    assert TechniqueId.PLAN_AND_SOLVE in plan.selected_techniques
    assert plan.engineered_prompt is not None
    assert "Plan-and-Solve" in plan.engineered_prompt

    # 8. Optional vs blocking clarification: missing attachable artifact uses placeholder; vague/contradictory blocks
    debug_placeholder = await engineer_prompt(
        EngineerRequest(prompt="Debug the attached Python script.")
    )
    assert debug_placeholder.detected_intent.clarification_required is False
    assert debug_placeholder.optional_clarifications
    assert debug_placeholder.engineered_prompt is not None
    assert "[PASTE PYTHON SCRIPT HERE]" in debug_placeholder.engineered_prompt

    vague = await engineer_prompt(EngineerRequest(prompt="Fix this"))
    assert vague.detected_intent.clarification_required is True
    assert vague.engineered_prompt is None
    assert vague.construction_source == "skipped"
    assert vague.detected_intent.clarification_questions

    contradict = analyze_lightweight(
        "Write a summary using at most 15 words and at least 80 words."
    )
    assert contradict.clarification_required is True


async def test_minimal_validation_does_not_block_prompt_engineering() -> None:
    ext = await engineer_prompt(
        EngineerRequest(
            prompt="Compare current EU compliance deadlines with official citations and verify every claim."
        )
    )
    assert ext.selected_techniques == (TechniqueId.CHAIN_OF_VERIFICATION,)
    assert ext.engineered_prompt is not None
    assert any("external" in lim.lower() for lim in ext.limitations)


async def test_run_single_prompt_with_and_without_baseline() -> None:
    provider = FakeProvider(
        Completion(
            '{"vendor":"Northwind","total":1280}',
            Usage(prompt_tokens=30, completion_tokens=12, total_tokens=42),
            finish_reason="stop",
        )
    )
    res_no_base = await execute_engineered_run(
        RunRequest(
            prompt="Translate 'Hello world' into French.",
            include_baseline=False,
        ),
        provider,
    )
    assert res_no_base.execution_status == "completed"
    assert res_no_base.provider_calls == 1
    assert res_no_base.baseline_comparison is None
    assert res_no_base.executed_stages == ("direct_execute",)

    # With optional baseline enabled -> 1 engineered call + 1 baseline call
    res_with_base = await execute_engineered_run(
        RunRequest(
            prompt="Translate 'Hello world' into French.",
            include_baseline=True,
        ),
        FakeProvider(
            Completion(
                "Bonjour le monde",
                Usage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
                finish_reason="stop",
            )
        ),
    )
    assert res_with_base.baseline_comparison is not None
    assert res_with_base.baseline_comparison.provider_calls == 1
    assert res_with_base.baseline_comparison.response == "Bonjour le monde"


async def test_run_executes_genuine_multi_stage_techniques_and_honest_validation() -> (
    None
):
    # Self-Consistency: runs 3 independent candidate generations and votes
    sc_prov = _DispatchProvider(
        dispatcher={
            "CandidateAnswer": json.dumps(
                {"reasoning_summary": "60+40 average harmonic=48", "final_answer": "48"}
            )
        },
        default_text="48",
    )
    sc_res = await execute_engineered_run(
        RunRequest(
            prompt="A train travels 120 km at 60 km/h and returns at 40 km/h. Compute the average speed."
        ),
        sc_prov,
    )
    assert sc_res.selected_techniques == (TechniqueId.SELF_CONSISTENCY,)
    assert sc_res.execution_status == "completed"
    assert sc_res.provider_calls == 3
    assert sc_res.response == "48"

    # Chain-of-Verification on external facts without retrieval reports unsupported_capability honestly
    cove_ext = await execute_engineered_run(
        RunRequest(
            prompt="Compare current retail prices from official live store pages and verify citations."
        ),
        FakeProvider(Completion("unused")),
    )
    assert cove_ext.execution_status == "unsupported_capability"
    assert cove_ext.provider_calls == 0

    # Supplied custom examples appear in engineered Few-Shot prompt cleanly
    custom_ex = (
        ExampleEntry(
            id="ex-1",
            task_category="analysis",
            output_format="json",
            input_text="Order #12 for $50",
            output_text='{"id": 12, "amount": 50}',
            provenance="user_supplied",
        ),
    )
    fs_eng = await engineer_prompt(
        EngineerRequest(
            prompt="Extract id and amount as JSON from Order #99 for $75.",
            supplied_examples=custom_ex,
        )
    )
    assert TechniqueId.DYNAMIC_FEW_SHOT in fs_eng.selected_techniques
    assert fs_eng.engineered_prompt and "Order #12" in fs_eng.engineered_prompt


async def test_lightweight_api_endpoints_and_provider_model_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    # 1. /api/v1/engineer works offline with zero provider credentials
    app_no_creds = create_app(None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_no_creds), base_url="http://local"
    ) as client:
        eng_resp = await client.post(
            "/api/v1/engineer",
            json={"prompt": "Translate 'Thank you' into German."},
        )
        assert eng_resp.status_code == 200
        parsed_eng = EngineerResponse.model_validate_json(eng_resp.content)
        assert parsed_eng.selected_techniques == (TechniqueId.DIRECT_PROMPTING,)
        assert (
            parsed_eng.engineered_prompt is not None
            and "Translate 'Thank you' into German." in parsed_eng.engineered_prompt
            and parsed_eng.engineered_prompt != "Translate 'Thank you' into German."
        )

        # /api/v1/analyze reports clear 502 message on ModelUnavailableError without exposing secrets
    app_unavail = create_app(
        FakeProvider(
            ModelUnavailableError("Model unavailable (HTTP 404, code=model_not_found)")
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_unavail), base_url="http://local"
    ) as client:
        ana_resp = await client.post("/api/v1/analyze", json={"instruction": "Say hi"})
        assert ana_resp.status_code == 502
        assert "unavailable" in ana_resp.json()["detail"].lower()

    # 2. Explicitly configured supported alternative model works without silent substitution, and HTTP 404 fails fast (1 attempt)
    seen_models: list[str] = []

    def groq_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_models.append(str(body["model"]))
        if body["model"] == "bad-model-id":
            return httpx.Response(
                404,
                json={
                    "error": {"code": "model_not_found", "message": "Model not found"}
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "Danke schön."}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 4,
                    "total_tokens": 16,
                },
            },
        )

    alt_provider = GroqProvider(
        Settings(
            api_key=SecretStr("test-key"), model="llama-3.3-70b-versatile", retries=2
        ),
        httpx.MockTransport(groq_handler),
    )
    app_alt = create_app(
        alt_provider,
        server_limits=ServerSecurityLimits(
            allowed_models=("llama-3.3-70b-versatile", "bad-model-id")
        ),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_alt), base_url="http://local"
    ) as client:
        run_ok = await client.post(
            "/api/v1/run",
            json={
                "prompt": "Translate 'Thank you' into German.",
                "model": "llama-3.3-70b-versatile",
            },
        )
        assert run_ok.status_code == 200
        parsed_run = RunResponse.model_validate_json(run_ok.content)
        assert parsed_run.execution_status == "completed"
        assert parsed_run.model == "llama-3.3-70b-versatile"
        assert parsed_run.response == "Danke schön."
        assert seen_models == ["llama-3.3-70b-versatile"]

        seen_models.clear()
        run_bad_model = await client.post(
            "/api/v1/run",
            json={
                "prompt": "Translate 'Thank you' into German.",
                "model": "bad-model-id",
            },
        )
        assert run_bad_model.status_code == 200
        parsed_bad = RunResponse.model_validate_json(run_bad_model.content)
        assert parsed_bad.execution_status == "model_unavailable"
        assert parsed_bad.provider_calls == 1
        assert seen_models == ["bad-model-id"]  # No silent fallback & no wasted retries
        assert parsed_bad.error and "bad-model-id" in parsed_bad.error


@pytest.mark.parametrize(
    ("name", "prompt", "context", "llm_json", "expected_tech", "expected_marker"),
    [
        (
            "translation",
            "Translate 'Good morning, how are you?' into Spanish.",
            (),
            json.dumps(
                {
                    "primary_objective": "Translate 'Good morning, how are you?' into Spanish.",
                    "task_category": "writing",
                    "task_complexity": "simple",
                    "expected_output": "Spanish translation",
                    "essential_constraints": [],
                    "missing_information": [],
                    "clarification_questions": [],
                    "clarification_required": False,
                    "characteristics": {
                        "multi_step_reasoning": False,
                        "sequential_dependencies": False,
                        "structured_output": False,
                        "creative_generation": False,
                        "has_negative_constraints": False,
                        "has_examples": False,
                        "needs_verification": False,
                        "needs_external_facts": False,
                        "already_clear_and_effective": True,
                    },
                }
            ),
            TechniqueId.DIRECT_PROMPTING,
            "Output Format: Return only the translation",
        ),
        (
            "math_reasoning",
            "First compute the subtotal for 3 items at $45 each, then apply a 12% discount to calculate the total.",
            (),
            json.dumps(
                {
                    "primary_objective": "First compute the subtotal for 3 items at $45 each, then apply a 12% discount to calculate the total.",
                    "task_category": "analysis",
                    "task_complexity": "complex",
                    "expected_output": "Final total dollar amount",
                    "essential_constraints": [],
                    "missing_information": [],
                    "clarification_questions": [],
                    "clarification_required": False,
                    "characteristics": {
                        "multi_step_reasoning": True,
                        "sequential_dependencies": True,
                        "structured_output": False,
                        "creative_generation": False,
                        "has_negative_constraints": False,
                        "has_examples": False,
                        "needs_verification": False,
                        "needs_external_facts": False,
                        "already_clear_and_effective": False,
                    },
                }
            ),
            TechniqueId.LEAST_TO_MOST,
            "Decomposition Guide:",
        ),
        (
            "cinematic_ad",
            "Create a 30-second vertical 9:16 storyboard for an espresso ad with warm tungsten lighting.",
            ("Brand note: zero dialogue",),
            json.dumps(
                {
                    "primary_objective": "Create a 30-second vertical 9:16 storyboard for an espresso ad with warm tungsten lighting.",
                    "task_category": "creative_video",
                    "task_complexity": "moderate",
                    "expected_output": "Structured scene-by-scene storyboard",
                    "essential_constraints": [
                        "30-second",
                        "vertical 9:16",
                        "warm tungsten lighting",
                    ],
                    "missing_information": [],
                    "clarification_questions": [],
                    "clarification_required": False,
                    "characteristics": {
                        "multi_step_reasoning": False,
                        "sequential_dependencies": False,
                        "structured_output": True,
                        "creative_generation": True,
                        "has_negative_constraints": False,
                        "has_examples": False,
                        "needs_verification": False,
                        "needs_external_facts": False,
                        "already_clear_and_effective": False,
                    },
                }
            ),
            TechniqueId.SELF_REFINE,
            "Refinement Checklist (Apply before finalizing):",
        ),
    ],
)
async def test_llm_assisted_lightweight_analysis_and_construction(
    name: str,
    prompt: str,
    context: tuple[str, ...],
    llm_json: str,
    expected_tech: TechniqueId,
    expected_marker: str,
) -> None:
    dispatcher = {
        "Prompt Engineering compiler": (
            f"[LLM Engineered ({expected_tech.value})]\n"
            f"Task: {prompt}\n"
            f"Context: {', '.join(context) if context else 'None'}\n"
            f"Marker: {expected_marker}"
        )
    }
    fake = _DispatchProvider(dispatcher=dispatcher, default_text=llm_json)
    app = create_app(fake)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        resp = await client.post(
            "/api/v1/engineer",
            json={
                "prompt": prompt,
                "context": list(context),
                "use_llm_analysis": True,
            },
        )
    assert resp.status_code == 200, name
    parsed = EngineerResponse.model_validate_json(resp.content)
    assert parsed.original_prompt == prompt
    assert parsed.detected_intent.available_context == context
    assert parsed.detected_intent.analysis_source == "llm_analyzer"
    assert parsed.analysis_source == "llm_analyzer"
    assert expected_tech in parsed.selected_techniques
    assert parsed.engineered_prompt is not None
    assert expected_marker in parsed.engineered_prompt
    for ctx_item in context:
        assert ctx_item in parsed.engineered_prompt
    assert "Extraction" not in fake.calls[0][0]
    if expected_tech == TechniqueId.DIRECT_PROMPTING:
        # Simple translation skips Call 2 (only 1 analysis call total)
        assert len(fake.calls) == 1
        assert parsed.construction_source == "skipped"
        assert parsed.engineering_usage.analysis_calls == 1
        assert parsed.engineering_usage.construction_calls == 0
        assert parsed.engineering_usage.total_calls == 1
    else:
        # Multi-stage / non-trivial prompt performs Call 1 analysis + Call 2 prompt construction
        assert len(fake.calls) == 2
        assert parsed.construction_source == "llm_constructor"
        assert parsed.engineering_usage.analysis_calls == 1
        assert parsed.engineering_usage.construction_calls == 1
        assert parsed.engineering_usage.total_calls == 2
        assert (
            "NEVER answer, solve, debug, translate, write code for, or execute"
            in fake.calls[1][0]
        )


@pytest.mark.parametrize(
    "bad_completion",
    [
        Completion("not valid json", finish_reason="stop"),
        Completion('{"primary_objective":', finish_reason="length"),
    ],
)
async def test_llm_analysis_failure_logs_sanitized_and_falls_back_honestly(
    bad_completion: Completion,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("WARNING")
    app = create_app(FakeProvider(bad_completion))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        resp = await client.post(
            "/api/v1/engineer",
            json={
                "prompt": "Translate 'Hello' into French.",
                "use_llm_analysis": True,
            },
        )
    assert resp.status_code == 200
    parsed = EngineerResponse.model_validate_json(resp.content)
    assert parsed.detected_intent.analysis_source == "deterministic_fallback"
    assert parsed.selected_techniques == (TechniqueId.DIRECT_PROMPTING,)
    assert parsed.engineered_prompt is not None
    assert any("deterministic fallback" in lim.lower() for lim in parsed.limitations)
    assert "falling back to deterministic analysis" in caplog.text.lower()


async def test_llm_analysis_exception_redacts_secrets_in_logs_and_limitations(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("WARNING")
    leaky_err = ModelUnavailableError(
        "HTTP 404 model_not_found Bearer gsk_super_secret_123"
    )
    res = await engineer_prompt(
        EngineerRequest(prompt="Translate 'Hello' into French.", use_llm_analysis=True),
        provider=FakeProvider(leaky_err),
    )
    assert res.detected_intent.analysis_source == "deterministic_fallback"
    assert any("deterministic fallback" in lim.lower() for lim in res.limitations)
    assert "gsk_super_secret_123" not in caplog.text
    assert "gsk_super_secret_123" not in " ".join(res.limitations)
    assert "[REDACTED]" in caplog.text
    assert res.construction_source == "deterministic_fallback"


async def test_intelligent_prompt_construction_and_selection_improvements(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Clear creative video ad without camera specs -> SELF_REFINE even if already_clear_and_effective=True
    video_res = await engineer_prompt(
        EngineerRequest(prompt="Create a cinematic advertisement for a sports car.")
    )
    assert video_res.task_category == Category.VIDEO
    assert video_res.detected_intent.clarification_required is False
    assert video_res.optional_clarifications
    assert video_res.selected_techniques == (TechniqueId.SELF_REFINE,)
    assert video_res.engineered_prompt is not None
    assert "Refinement Checklist" in video_res.engineered_prompt
    assert (
        video_res.execution_strategy and video_res.execution_strategy.executed is False
    )

    # Same rule holds when LLM analyzer marks already_clear_and_effective=True on a creative video task
    video_llm_intent = json.dumps(
        {
            "primary_objective": "Create a cinematic advertisement for a sports car.",
            "task_category": "creative_video",
            "task_complexity": "simple",
            "expected_output": "Cinematic advertisement brief/script",
            "essential_constraints": [],
            "missing_information": [],
            "clarification_questions": [],
            "optional_clarifications": [
                "Camera models and shot durations are open creative choices."
            ],
            "clarification_required": False,
            "characteristics": {
                "multi_step_reasoning": False,
                "sequential_dependencies": False,
                "structured_output": False,
                "creative_generation": True,
                "has_negative_constraints": False,
                "has_examples": False,
                "needs_verification": False,
                "needs_external_facts": False,
                "already_clear_and_effective": True,
            },
        }
    )
    video_prov = _DispatchProvider(
        dispatcher={
            "Prompt Engineering compiler": (
                "Creative Brief: Create a cinematic advertisement for a sports car.\n"
                "Refinement Checklist: Check visual pacing, lighting contrast, and sound cues."
            )
        },
        default_text=video_llm_intent,
    )
    video_assisted = await engineer_prompt(
        EngineerRequest(
            prompt="Create a cinematic advertisement for a sports car.",
            use_llm_analysis=True,
        ),
        provider=video_prov,
    )
    assert video_assisted.selected_techniques == (TechniqueId.SELF_REFINE,)
    assert video_assisted.construction_source == "llm_constructor"
    assert video_assisted.engineering_usage.total_calls == 2

    # 2. Backend architecture with unspecified stack -> SOFTWARE + PLAN_AND_SOLVE + optional clarifications, NOT external_facts
    arch = await engineer_prompt(
        EngineerRequest(
            prompt="Design a backend that handles thousands of requests during database outages."
        )
    )
    assert arch.task_category == Category.SOFTWARE
    assert arch.detected_intent.clarification_required is False
    assert arch.detected_intent.characteristics.needs_external_facts is False
    assert arch.optional_clarifications
    assert TechniqueId.PLAN_AND_SOLVE in arch.selected_techniques
    assert (
        "architecture"
        in arch.selection_reasons[TechniqueId.PLAN_AND_SOLVE.value].lower()
    )
    assert arch.engineered_prompt is not None
    assert "Plan-and-Solve" in arch.engineered_prompt

    # 3. Relevant few-shot selection excludes unrelated same-format ticket-classification example
    extract = await engineer_prompt(
        EngineerRequest(
            prompt="Extract vendor and total_eur as raw JSON with zero markdown fences.",
            context=("Invoice INV-42 total 150 EUR.",),
        )
    )
    assert extract.engineered_prompt is not None
    assert "Purchased Notebook" in extract.engineered_prompt
    assert "Password reset link" not in extract.engineered_prompt

    # 4. Least-to-Most does NOT naively split ordinary multi-clause sentences into subproblems
    plain_multi = await engineer_prompt(
        EngineerRequest(
            prompt="Write clearly, keep it concise, and deliver final notes."
        )
    )
    assert TechniqueId.LEAST_TO_MOST not in plain_multi.selected_techniques

    # 5. Call 2 prompt construction explicit fallback preserves constraints & logs safely
    caplog.set_level("WARNING")
    math_intent = json.dumps(
        {
            "primary_objective": "First compute the subtotal for 3 items at $45 each, then apply a 12% discount to calculate the total.",
            "task_category": "analysis",
            "task_complexity": "complex",
            "expected_output": "Final total dollar amount",
            "essential_constraints": ["Show intermediate subtotal"],
            "missing_information": [],
            "clarification_questions": [],
            "optional_clarifications": [],
            "clarification_required": False,
            "characteristics": {
                "multi_step_reasoning": True,
                "sequential_dependencies": True,
                "structured_output": False,
                "creative_generation": False,
                "has_negative_constraints": False,
                "has_examples": False,
                "needs_verification": False,
                "needs_external_facts": False,
                "already_clear_and_effective": False,
            },
        }
    )
    # Provider returns valid Call 1 intent JSON, then exposed private reasoning for Call 2 -> triggers deterministic_fallback
    fallback_c2_prov = _DispatchProvider(
        dispatcher={
            "Prompt Engineering compiler": "<think>internal hidden reasoning</think>\nFinal draft prompt"
        },
        default_text=math_intent,
    )
    c2_fb = await engineer_prompt(
        EngineerRequest(
            prompt="First compute the subtotal for 3 items at $45 each, then apply a 12% discount to calculate the total.",
            use_llm_analysis=True,
        ),
        provider=fallback_c2_prov,
    )
    assert c2_fb.analysis_source == "llm_analyzer"
    assert c2_fb.construction_source == "deterministic_fallback"
    assert c2_fb.engineering_usage.analysis_calls == 1
    assert c2_fb.engineering_usage.construction_calls == 1
    assert c2_fb.engineered_prompt is not None
    assert "Show intermediate subtotal" in c2_fb.engineered_prompt
    assert any("construction failed" in lim.lower() for lim in c2_fb.limitations)

    # 6. /api/v1/run (execute_engineered_run) with pre-built engineered_prompt avoids repeating LLM analysis
    run_prov = _DispatchProvider(
        dispatcher={
            "ordered_steps": json.dumps(
                {
                    "variables_and_inputs": [
                        "High read/write traffic",
                        "Database outage tolerance",
                    ],
                    "ordered_steps": [
                        "Use circuit breakers and read replicas",
                        "Serve cached fallback data with idempotent write queues",
                    ],
                    "constraint_checks": ["No single database point of failure"],
                }
            )
        },
        default_text="Architecture Plan: Deploy circuit breakers, read-replica failover, and asynchronous write buffering.",
    )
    run_res = await execute_engineered_run(
        RunRequest(
            prompt=arch.original_prompt,
            engineered_prompt=arch.engineered_prompt,
            selected_techniques=arch.selected_techniques,
            detected_intent=arch.detected_intent,
            use_llm_analysis=True,
        ),
        run_prov,
    )
    assert run_res.execution_status == "completed"
    assert run_res.engineering_usage.total_calls == 0
    assert (
        run_res.provider_calls == 2
    )  # Plan-and-Solve: plan + solve only (no re-analysis)

    # Also verify single-prompt Run directly executes provided engineered_prompt with 1 downstream call and 0 analysis calls
    direct_run_prov = FakeProvider(
        Completion(
            "Placeholder script ready.",
            Usage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
            finish_reason="stop",
        )
    )
    # Unresolved placeholder in engineered_prompt without context MUST block execution (0 provider calls)
    blocked_placeholder_run = await execute_engineered_run(
        RunRequest(
            prompt="Debug the attached Python script.",
            engineered_prompt="Custom engineered debugging prompt [PASTE PYTHON SCRIPT HERE]",
            use_llm_analysis=True,
        ),
        direct_run_prov,
    )
    assert blocked_placeholder_run.execution_status == "clarification_required"
    assert blocked_placeholder_run.provider_calls == 0
    assert (
        blocked_placeholder_run.error
        and "placeholder" in blocked_placeholder_run.error.lower()
    )

    # Providing real input in context allows execution with 1 downstream call and 0 analysis calls
    direct_run = await execute_engineered_run(
        RunRequest(
            prompt="Debug the attached Python script.",
            context=("def divide(a, b): return a / b",),
            engineered_prompt="Custom engineered debugging prompt: review context script",
            use_llm_analysis=True,
        ),
        direct_run_prov,
    )
    assert direct_run.execution_status == "completed"
    assert direct_run.engineering_usage.total_calls == 0
    assert direct_run.provider_calls == 1
    assert "Custom engineered debugging prompt" in direct_run_prov.calls[0][1]


async def test_engineer_timing_and_separate_token_accounting() -> None:
    # 1. Offline deterministic mode records zero provider time and local timings
    offline = await engineer_prompt(
        EngineerRequest(prompt="Translate 'Hello world' into French.")
    )
    assert offline.timings.provider_request_seconds == 0.0
    assert offline.timings.analysis_provider_seconds == 0.0
    assert offline.timings.construction_provider_seconds == 0.0
    assert offline.timings.total_request_seconds >= 0.0
    assert offline.engineering_usage.analysis_prompt_tokens is None
    assert offline.engineering_usage.construction_prompt_tokens is None

    # 2. Assisted 2-call endpoint reports distinct stage timings and separate analysis vs construction tokens
    class _TimedTwoCallProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__(Completion("unused"))
            self.seq = 0

        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object],
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            self.seq += 1
            self.calls.append((system, user, schema))
            await asyncio.sleep(0.02 if self.seq == 1 else 0.03)
            if self.seq == 1:
                return Completion(
                    json.dumps(
                        {
                            "primary_objective": "Design a resilient backend service during database outages.",
                            "task_category": "software_engineering",
                            "task_complexity": "complex",
                            "expected_output": "Architecture specification",
                            "essential_constraints": ["Zero silent data loss"],
                            "missing_information": [],
                            "clarification_questions": [],
                            "optional_clarifications": ["Tech stack unspecified"],
                            "clarification_required": False,
                            "characteristics": {
                                "multi_step_reasoning": True,
                                "sequential_dependencies": False,
                                "structured_output": False,
                                "creative_generation": False,
                                "has_negative_constraints": False,
                                "has_examples": False,
                                "needs_verification": False,
                                "needs_external_facts": False,
                                "already_clear_and_effective": False,
                            },
                        }
                    ),
                    Usage(prompt_tokens=110, completion_tokens=70, total_tokens=180),
                    finish_reason="stop",
                )
            return Completion(
                "Plan and design a resilient backend preserving zero silent data loss.",
                Usage(prompt_tokens=240, completion_tokens=160, total_tokens=400),
                finish_reason="stop",
            )

    prov = _TimedTwoCallProvider()
    app = create_app(prov)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        resp = await client.post(
            "/api/v1/engineer",
            json={
                "prompt": "Design a backend that handles thousands of requests during database outages.",
                "use_llm_analysis": True,
            },
        )
    assert resp.status_code == 200
    parsed = EngineerResponse.model_validate_json(resp.content)

    # Separate analysis vs construction token metrics preserved alongside totals
    assert parsed.engineering_usage.analysis_calls == 1
    assert parsed.engineering_usage.construction_calls == 1
    assert parsed.engineering_usage.total_calls == 2
    assert parsed.engineering_usage.analysis_prompt_tokens == 110
    assert parsed.engineering_usage.analysis_completion_tokens == 70
    assert parsed.engineering_usage.analysis_total_tokens == 180
    assert parsed.engineering_usage.construction_prompt_tokens == 240
    assert parsed.engineering_usage.construction_completion_tokens == 160
    assert parsed.engineering_usage.construction_total_tokens == 400
    assert parsed.engineering_usage.prompt_tokens == 350
    assert parsed.engineering_usage.completion_tokens == 230
    assert parsed.engineering_usage.total_tokens == 580

    # Lightweight timings reflect both stage breakdown and provider round-trips
    assert parsed.timings.analysis_provider_seconds >= 0.015
    assert parsed.timings.construction_provider_seconds >= 0.025
    assert parsed.timings.provider_request_seconds == pytest.approx(
        parsed.timings.analysis_provider_seconds
        + parsed.timings.construction_provider_seconds,
        abs=1e-5,
    )
    assert (
        parsed.timings.intent_analysis_seconds
        >= parsed.timings.analysis_provider_seconds
    )
    assert (
        parsed.timings.prompt_construction_seconds
        >= parsed.timings.construction_provider_seconds
    )
    assert parsed.timings.technique_selection_seconds >= 0.0
    assert (
        parsed.timings.total_request_seconds >= parsed.timings.provider_request_seconds
    )


async def test_groq_transport_analysis_json_and_construction_plain_text() -> None:
    captured_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_bodies.append(body)
        if len(captured_bodies) == 1:
            content = json.dumps(
                {
                    "primary_objective": "Design a fault-tolerant backend outputting status JSON schema.",
                    "task_category": "software_engineering",
                    "task_complexity": "complex",
                    "expected_output": "Architecture plan with example JSON output",
                    "essential_constraints": ["Preserve zero silent failures"],
                    "missing_information": [],
                    "clarification_questions": [],
                    "optional_clarifications": ["Tech stack unspecified"],
                    "clarification_required": False,
                    "characteristics": {
                        "multi_step_reasoning": True,
                        "sequential_dependencies": False,
                        "structured_output": True,
                        "creative_generation": False,
                        "has_negative_constraints": False,
                        "has_examples": False,
                        "needs_verification": False,
                        "needs_external_facts": False,
                        "already_clear_and_effective": False,
                    },
                }
            )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": content}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": 130,
                        "completion_tokens": 60,
                        "total_tokens": 190,
                    },
                },
            )
        plain_prompt = (
            "Task: Design a fault-tolerant backend.\n\n"
            "Approach:\n1. Identify failure modes.\n2. Guarantee zero silent failures.\n\n"
            'Example output JSON:\n```json\n{"status": "degraded", "queued": 12}\n```'
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": plain_prompt}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 210,
                    "completion_tokens": 95,
                    "total_tokens": 305,
                },
            },
        )

    prov = GroqProvider(
        Settings(api_key=SecretStr("test-key"), model="qwen/qwen3.8-27b", retries=0),
        transport=httpx.MockTransport(handler),
    )
    res = await engineer_prompt(
        EngineerRequest(
            prompt="Design a fault-tolerant backend with JSON status output.",
            use_llm_analysis=True,
        ),
        provider=prov,
    )
    assert len(captured_bodies) == 2
    assert captured_bodies[0].get("response_format") == {"type": "json_object"}
    assert "response_format" not in captured_bodies[1]
    assert captured_bodies[0].get("model") == "qwen/qwen3.8-27b"
    assert captured_bodies[1].get("model") == "qwen/qwen3.8-27b"
    assert res.analysis_source == "llm_analyzer"
    assert res.construction_source == "llm_constructor"
    assert res.engineered_prompt is not None
    assert '{"status": "degraded", "queued": 12}' in res.engineered_prompt
    assert res.engineering_usage.analysis_prompt_tokens == 130
    assert res.engineering_usage.construction_completion_tokens == 95


@pytest.mark.parametrize(
    "bad_c2",
    [
        Completion(
            "   \n\t  ",
            Usage(prompt_tokens=50, completion_tokens=1),
            finish_reason="stop",
        ),
        Completion(
            "Partial prompt...",
            Usage(prompt_tokens=50, completion_tokens=1024),
            finish_reason="length",
        ),
        Completion(
            "<think>Let me analyze first</think>\nTask: Write a haiku.",
            Usage(prompt_tokens=50, completion_tokens=20),
            finish_reason="stop",
        ),
    ],
)
async def test_construction_validation_rejects_empty_truncated_and_private_reasoning(
    bad_c2: Completion,
) -> None:
    intent_ok = json.dumps(
        {
            "primary_objective": "Design a fault-tolerant API service.",
            "task_category": "software_engineering",
            "task_complexity": "complex",
            "expected_output": "Architecture design",
            "essential_constraints": [],
            "missing_information": [],
            "clarification_questions": [],
            "optional_clarifications": [],
            "clarification_required": False,
            "characteristics": {
                "multi_step_reasoning": True,
                "sequential_dependencies": False,
                "structured_output": False,
                "creative_generation": False,
                "has_negative_constraints": False,
                "has_examples": False,
                "needs_verification": False,
                "needs_external_facts": False,
                "already_clear_and_effective": False,
            },
        }
    )

    class _BadC2Provider(FakeProvider):
        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object],
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            self.calls.append((system, user, schema))
            if len(self.calls) == 1:
                return Completion(
                    intent_ok,
                    Usage(prompt_tokens=100, completion_tokens=50),
                    finish_reason="stop",
                )
            return bad_c2

    res = await engineer_prompt(
        EngineerRequest(
            prompt="Design a fault-tolerant API service.",
            use_llm_analysis=True,
        ),
        provider=_BadC2Provider(Completion("unused")),
    )
    assert res.analysis_source == "llm_analyzer"
    assert res.construction_source == "deterministic_fallback"
    assert res.engineering_usage.analysis_calls == 1
    assert res.engineering_usage.construction_calls == 1
    assert res.engineered_prompt is not None
    assert "Plan-and-Solve" in res.engineered_prompt
    assert any("deterministic fallback" in lim.lower() for lim in res.limitations)


async def test_proportionality_intent_preservation_and_domain_guidance() -> None:
    # 1. Short recruiter follow-up message -> concise Direct Prompting without email/subject or arbitrary word bloat
    recruiter = await engineer_prompt(
        EngineerRequest(
            prompt="Write a short recruiter follow-up message after our interview."
        )
    )
    assert recruiter.selected_techniques == (TechniqueId.DIRECT_PROMPTING,)
    assert recruiter.engineered_prompt is not None
    assert len(recruiter.engineered_prompt) < 240
    assert "subject line" not in recruiter.engineered_prompt.lower()
    assert "act as" not in recruiter.engineered_prompt.lower()

    # In assisted mode, simple recruiter message skips Call 2 (total_calls=1)
    recruiter_llm = FakeProvider(
        Completion(
            json.dumps(
                {
                    "primary_objective": "Write a short recruiter follow-up message after our interview.",
                    "task_category": "writing",
                    "task_complexity": "simple",
                    "expected_output": None,
                    "essential_constraints": [],
                    "missing_information": [],
                    "clarification_questions": [],
                    "optional_clarifications": [],
                    "clarification_required": False,
                    "characteristics": {
                        "multi_step_reasoning": False,
                        "sequential_dependencies": False,
                        "structured_output": False,
                        "creative_generation": False,
                        "has_negative_constraints": False,
                        "has_examples": False,
                        "needs_verification": False,
                        "needs_external_facts": False,
                        "already_clear_and_effective": True,
                    },
                }
            ),
            Usage(prompt_tokens=90, completion_tokens=45),
            finish_reason="stop",
        )
    )
    recruiter_assisted = await engineer_prompt(
        EngineerRequest(
            prompt="Write a short recruiter follow-up message after our interview.",
            use_llm_analysis=True,
        ),
        provider=recruiter_llm,
    )
    assert recruiter_assisted.construction_source == "skipped"
    assert recruiter_assisted.engineering_usage.total_calls == 1

    # 2. Already effective Python review prompt (inline vs missing function)
    py_inline = await engineer_prompt(
        EngineerRequest(
            prompt="Review this Python function for edge cases: def add(a, b): return a + b"
        )
    )
    assert py_inline.selected_techniques == (TechniqueId.DIRECT_PROMPTING,)
    assert py_inline.engineered_prompt is not None
    assert "[PASTE" not in py_inline.engineered_prompt

    py_missing = await engineer_prompt(
        EngineerRequest(prompt="Review this Python function.")
    )
    assert py_missing.detected_intent.clarification_required is False
    assert py_missing.engineered_prompt is not None
    assert "[PASTE PYTHON FUNCTION HERE]" in py_missing.engineered_prompt

    # 3. Missing PDF & Dataset produce exact reusable placeholders and resist false LLM blocking
    pdf_res = await engineer_prompt(
        EngineerRequest(prompt="Summarize the attached PDF.")
    )
    assert pdf_res.detected_intent.clarification_required is False
    assert pdf_res.engineered_prompt is not None
    assert "[ATTACH OR PASTE DOCUMENT]" in pdf_res.engineered_prompt

    ds_res = await engineer_prompt(EngineerRequest(prompt="Analyze this dataset."))
    assert ds_res.detected_intent.clarification_required is False
    assert ds_res.engineered_prompt is not None
    assert "[PROVIDE DATASET HERE]" in ds_res.engineered_prompt

    # False LLM clarification_required=true for missing PDF must not block reusable prompt construction
    false_block_prov = _DispatchProvider(
        dispatcher={
            "Prompt Engineering compiler": "Summarize the document cleanly.\n\nInput Material:\n[ATTACH OR PASTE DOCUMENT]"
        },
        default_text=json.dumps(
            {
                "primary_objective": "Summarize the attached PDF.",
                "task_category": "writing",
                "task_complexity": "simple",
                "expected_output": "Concise summary",
                "essential_constraints": [],
                "missing_information": ["PDF file was not attached."],
                "clarification_questions": ["Please attach the PDF."],
                "optional_clarifications": [],
                "clarification_required": True,
                "characteristics": {
                    "multi_step_reasoning": False,
                    "sequential_dependencies": False,
                    "structured_output": False,
                    "creative_generation": False,
                    "has_negative_constraints": False,
                    "has_examples": False,
                    "needs_verification": False,
                    "needs_external_facts": False,
                    "already_clear_and_effective": False,
                },
            }
        ),
    )
    pdf_assisted = await engineer_prompt(
        EngineerRequest(prompt="Summarize the attached PDF.", use_llm_analysis=True),
        provider=false_block_prov,
    )
    assert pdf_assisted.detected_intent.clarification_required is False
    assert pdf_assisted.optional_clarifications
    assert pdf_assisted.engineered_prompt is not None
    assert "[ATTACH OR PASTE DOCUMENT]" in pdf_assisted.engineered_prompt

    # 4. Informal RAG application request -> SOFTWARE, no fake external_facts, includes grounding discipline
    rag = await engineer_prompt(
        EngineerRequest(
            prompt="Help me design a RAG app for internal policies with page citations."
        )
    )
    assert rag.task_category == Category.SOFTWARE
    assert rag.detected_intent.characteristics.needs_external_facts is False
    assert rag.engineered_prompt is not None
    assert "retrieval relevance" in rag.engineered_prompt.lower()
    assert "page citations" in rag.engineered_prompt.lower()

    # 5. Creative video generation -> directly usable prompt without bloat
    creative = await engineer_prompt(
        EngineerRequest(prompt="Create a cinematic advertisement for a sports car.")
    )
    assert creative.task_category == Category.VIDEO
    assert creative.engineered_prompt is not None
    assert "[PASTE" not in creative.engineered_prompt

    # 6. Genuinely ambiguous & contradictory prompts still block cleanly
    ambig = await engineer_prompt(EngineerRequest(prompt="Write something."))
    assert ambig.detected_intent.clarification_required is True
    assert ambig.engineered_prompt is None

    contradict = await engineer_prompt(
        EngineerRequest(
            prompt="Write a summary using at most 15 words and at least 80 words."
        )
    )
    assert contradict.detected_intent.clarification_required is True
    assert contradict.engineered_prompt is None
