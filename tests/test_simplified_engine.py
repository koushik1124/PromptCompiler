"""Essential tests for the simplified PromptCompiler engineer and run workflow."""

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

    # 8. Ambiguous / contradictory prompts trigger clarification without inventing context
    ambig = await engineer_prompt(
        EngineerRequest(prompt="Debug the attached Python script.")
    )
    assert ambig.detected_intent.clarification_required is True
    assert ambig.engineered_prompt is None
    assert ambig.detected_intent.clarification_questions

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
    fake = FakeProvider(
        Completion(
            llm_json,
            Usage(prompt_tokens=120, completion_tokens=85),
            finish_reason="stop",
        )
    )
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
    assert len(fake.calls) == 1  # Exactly one LLM call for lightweight intent analysis
    assert "Extraction" not in fake.calls[0][0]
    parsed = EngineerResponse.model_validate_json(resp.content)
    assert parsed.original_prompt == prompt
    assert parsed.detected_intent.available_context == context
    assert parsed.detected_intent.analysis_source == "llm_analyzer"
    assert expected_tech in parsed.selected_techniques
    assert parsed.engineered_prompt is not None
    assert expected_marker in parsed.engineered_prompt
    for ctx_item in context:
        assert ctx_item in parsed.engineered_prompt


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
