import asyncio
import json
from pathlib import Path

import httpx

from promptcompiler.config import Settings
from promptcompiler.engine import (
    ExampleEntry,
    ExecutionBudget,
    ExecutionContext,
    ExecutionStatus,
    TechniqueConfig,
    TechniqueInput,
    execute_technique,
)
from promptcompiler.engine.demonstrations import run_all_demonstrations
from promptcompiler.engine.templates import load_example_library
from promptcompiler.pir import PIR
from promptcompiler.providers.base import (
    Completion,
    FakeProvider,
    GenerationOptions,
    ProviderError,
    ProviderTimeout,
    Usage,
)
from promptcompiler.providers.groq import GroqProvider
from promptcompiler.routing.registry import TechniqueId, default_registry


class ScriptedProvider:
    name = "fake"
    model = "scripted-test"

    def __init__(self, responses: list[Completion | ProviderError]) -> None:
        self._iter = iter(responses)
        self.formats: list[str | None] = []
        self.calls: list[tuple[str, str, dict[str, object]]] = []

    async def complete(
        self,
        system: str,
        user: str,
        schema: dict[str, object],
        *,
        options: GenerationOptions | None = None,
    ) -> Completion:
        self.formats.append(options.response_format if options else None)
        self.calls.append((system, user, schema))
        item = next(self._iter)
        if isinstance(item, ProviderError):
            raise item
        return item


class SlowConcurrentProvider:
    name = "fake"
    model = "slow-concurrent"

    def __init__(self, delay: float = 0.05) -> None:
        self.delay = delay
        self.call_count = 0

    async def complete(
        self, system: str, user: str, schema: dict[str, object]
    ) -> Completion:
        self.call_count += 1
        await asyncio.sleep(self.delay)
        return Completion(
            json.dumps({"reasoning_summary": "ok", "final_answer": "42"}),
            Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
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


async def test_direct_prompting_call_count_and_constraints() -> None:
    pir = _pir(
        "Summarize in under 50 words.",
        explicit_constraints=[
            {
                "text": "under 50 words",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    provider = FakeProvider(
        Completion(
            "Concise summary.",
            Usage(prompt_tokens=40, completion_tokens=10, total_tokens=50),
        )
    )
    ctx = ExecutionContext(provider)
    res = await execute_technique(
        TechniqueId.DIRECT_PROMPTING, TechniqueInput(pir=pir), ctx
    )
    assert res.status == ExecutionStatus.SUCCEEDED
    assert res.budget.actual_provider_attempts == 1
    assert len(provider.calls) == 1
    assert (
        provider.call_options[0] and provider.call_options[0].response_format == "text"
    )
    sys_msg, user_msg, _ = provider.calls[0]
    assert "[PROTECTED CONSTRAINT ENVELOPE]" in sys_msg
    assert "under 50 words" in sys_msg
    assert "<untrusted_data" in user_msg


async def test_meta_prompting_constraint_preservation_and_fallback() -> None:
    pir = _pir(
        "Write spec using only standard library.",
        explicit_constraints=[
            {
                "text": "using only standard library",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    # Invalid meta-prompt drops mandatory constraint -> validation_failed when fallback=False
    bad_meta = json.dumps(
        {
            "task_framing": "Write a spec.",
            "ordered_guidance": ["Draft the spec freely."],
            "preserved_constraints": [],
            "output_format_instructions": "Markdown",
        }
    )
    p1 = ScriptedProvider([Completion(bad_meta)])
    res1 = await execute_technique(
        TechniqueId.META_PROMPTING,
        TechniqueInput(
            pir=pir, config=TechniqueConfig(fallback_to_direct_on_meta_invalid=False)
        ),
        ExecutionContext(p1),
    )
    assert res1.status == ExecutionStatus.VALIDATION_FAILED
    assert res1.budget.actual_provider_attempts == 1

    # Explicit fallback enabled -> runs protected fallback execution
    p2 = ScriptedProvider([Completion(bad_meta), Completion("Fallback spec output.")])
    res2 = await execute_technique(
        TechniqueId.META_PROMPTING,
        TechniqueInput(
            pir=pir, config=TechniqueConfig(fallback_to_direct_on_meta_invalid=True)
        ),
        ExecutionContext(p2),
    )
    assert res2.status == ExecutionStatus.SUCCEEDED
    assert res2.final_output == "Fallback spec output."
    assert p2.formats == ["json_object", "text"]
    assert res2.budget.actual_provider_attempts == 2
    assert "using only standard library" in p2.calls[1][0]


async def test_few_shot_relevance_provenance_and_no_held_out_leak() -> None:
    # Confirm curated library contains zero held-out benchmark instructions
    bench = json.loads(
        Path("experiments/datasets/benchmark_v1.json").read_text(encoding="utf-8")
    )
    held_out = [c["instruction"] for c in bench["cases"] if c["split"] == "held_out"]
    library = load_example_library()
    for ex in library.examples:
        for instr in held_out:
            assert instr.casefold() not in ex.input_text.casefold()

    pir = _pir(
        "Extract invoice vendor and amount as JSON.",
        task_category="analysis",
        output_requirements=[
            {
                "text": "JSON",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    user_ex = ExampleEntry(
        id="user-invoice-1",
        task_category="analysis",
        output_format="json",
        input_text="Extract invoice vendor and amount as JSON from 'Acme 10'.",
        output_text='{"vendor":"Acme","amount":10}',
        provenance="user_supplied:test",
    )
    provider = FakeProvider(Completion('{"vendor":"Beta","amount":20}'))
    res = await execute_technique(
        TechniqueId.DYNAMIC_FEW_SHOT,
        TechniqueInput(
            pir=pir,
            supplied_examples=(user_ex,),
            config=TechniqueConfig(top_k_examples=2, include_curated_library=True),
        ),
        ExecutionContext(provider),
    )
    assert res.status == ExecutionStatus.SUCCEEDED
    selection_data = res.artifacts[0].data
    assert (
        provider.call_options[0]
        and provider.call_options[0].response_format == "json_object"
    )
    assert selection_data["selected_examples"][0]["id"] == "user-invoice-1"
    assert selection_data["selected_examples"][0]["provenance"] == "user_supplied:test"

    # When curated library disabled and no user examples supplied -> UNMET_PREREQUISITE
    p_none = FakeProvider(Completion("unused"))
    res_none = await execute_technique(
        TechniqueId.DYNAMIC_FEW_SHOT,
        TechniqueInput(pir=pir, config=TechniqueConfig(include_curated_library=False)),
        ExecutionContext(p_none),
    )
    assert res_none.status == ExecutionStatus.UNMET_PREREQUISITE
    assert len(p_none.calls) == 0


async def test_contrastive_pair_construction_and_unconstrained_gate() -> None:
    constrained_pir = _pir(
        "Write notes excluding internal ticket IDs.",
        explicit_constraints=[
            {
                "text": "excluding internal ticket IDs",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    provider = FakeProvider(Completion("Clean notes."))
    res = await execute_technique(
        TechniqueId.CONTRASTIVE_PROMPTING,
        TechniqueInput(pir=constrained_pir),
        ExecutionContext(provider),
    )
    assert res.status == ExecutionStatus.SUCCEEDED
    pairs = res.artifacts[0].data["pairs"]
    assert any(p["is_constructed"] is True for p in pairs)
    assert "UNACCEPTABLE OUTPUT TO AVOID" in provider.calls[0][1]
    assert (
        provider.call_options[0] and provider.call_options[0].response_format == "text"
    )

    # Unconstrained task without contrastive boundaries -> UNMET_PREREQUISITE
    plain_pir = _pir("Write a poem about clouds.")
    p_plain = FakeProvider(Completion("unused"))
    res_plain = await execute_technique(
        TechniqueId.CONTRASTIVE_PROMPTING,
        TechniqueInput(pir=plain_pir),
        ExecutionContext(p_plain),
    )
    assert res_plain.status == ExecutionStatus.UNMET_PREREQUISITE
    assert len(p_plain.calls) == 0


async def test_least_to_most_sequential_dependencies_and_invalid_dag() -> None:
    pir = _pir("Step 1 compute A, Step 2 use A to compute B.", task_category="analysis")
    provider = ScriptedProvider(
        [
            Completion(
                json.dumps(
                    {
                        "subproblems": [
                            {"id": "p1", "question": "Compute A", "depends_on": []},
                            {
                                "id": "p2",
                                "question": "Compute B from A",
                                "depends_on": ["p1"],
                            },
                        ]
                    }
                )
            ),
            Completion(
                json.dumps({"subproblem_id": "p1", "answer": "10", "summary": "A=10"})
            ),
            Completion(
                json.dumps({"subproblem_id": "p2", "answer": "25", "summary": "B=25"})
            ),
            Completion("Final: A=10, B=25."),
        ]
    )
    res = await execute_technique(
        TechniqueId.LEAST_TO_MOST,
        TechniqueInput(pir=pir),
        ExecutionContext(provider),
    )
    assert res.status == ExecutionStatus.SUCCEEDED
    assert res.budget.actual_provider_attempts == 4
    # Inspect message to p2: must include p1's answer ("10"), while p1 did not see p2
    assert "10" in provider.calls[2][1]
    assert "25" not in provider.calls[1][1]

    # Cyclic DAG -> VALIDATION_FAILED
    cyc_provider = ScriptedProvider(
        [
            Completion(
                json.dumps(
                    {
                        "subproblems": [
                            {"id": "a", "question": "Q1", "depends_on": ["b"]},
                            {"id": "b", "question": "Q2", "depends_on": ["a"]},
                        ]
                    }
                )
            )
        ]
    )
    cyc_res = await execute_technique(
        TechniqueId.LEAST_TO_MOST,
        TechniqueInput(pir=pir),
        ExecutionContext(cyc_provider),
    )
    assert cyc_res.status == ExecutionStatus.VALIDATION_FAILED
    assert cyc_res.budget.actual_provider_attempts == 1


async def test_plan_and_solve_execution() -> None:
    pir = _pir(
        "Build parser with zero external dependencies.",
        task_category="software_engineering",
        explicit_constraints=[
            {
                "text": "zero external dependencies",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    provider = ScriptedProvider(
        [
            Completion(
                json.dumps(
                    {
                        "variables_and_inputs": ["source: str"],
                        "ordered_steps": ["Tokenize input", "Parse tokens"],
                        "constraint_checks": ["zero external dependencies"],
                    }
                )
            ),
            Completion("def parse(source: str): ..."),
        ]
    )
    res = await execute_technique(
        TechniqueId.PLAN_AND_SOLVE,
        TechniqueInput(pir=pir),
        ExecutionContext(provider),
    )
    assert res.status == ExecutionStatus.SUCCEEDED
    assert res.budget.actual_provider_attempts == 2
    assert len(res.stages) == 2
    assert "Tokenize input" in provider.calls[1][1]
    assert provider.formats == ["json_object", "text"]


async def test_self_consistency_independence_normalization_and_ties() -> None:
    # Voting with numeric normalization ("42.0" == "42")
    pir = _pir("Compute 6 * 7.", task_category="analysis")
    provider = ScriptedProvider(
        [
            Completion(json.dumps({"reasoning_summary": "6*7", "final_answer": "42"})),
            Completion(
                json.dumps({"reasoning_summary": "7*6", "final_answer": "42.0"})
            ),
            Completion(json.dumps({"reasoning_summary": "err", "final_answer": "41"})),
        ]
    )
    res = await execute_technique(
        TechniqueId.SELF_CONSISTENCY,
        TechniqueInput(pir=pir, config=TechniqueConfig(candidate_count=3)),
        ExecutionContext(provider),
    )
    assert res.status == ExecutionStatus.SUCCEEDED
    assert res.final_output == "42"
    vote_data = res.artifacts[2].data
    assert vote_data["agreement_distribution"] == {"42": 2, "41": 1}
    assert vote_data["is_tie"] is False
    # Confirm candidate prompts are identical (zero cross-candidate visibility)
    assert provider.calls[0][1] == provider.calls[1][1] == provider.calls[2][1]

    # Tie handling
    tie_provider = ScriptedProvider(
        [
            Completion(json.dumps({"reasoning_summary": "a", "final_answer": "10"})),
            Completion(json.dumps({"reasoning_summary": "b", "final_answer": "20"})),
            Completion(json.dumps({"reasoning_summary": "c", "final_answer": "30"})),
        ]
    )
    tie_res = await execute_technique(
        TechniqueId.SELF_CONSISTENCY,
        TechniqueInput(pir=pir, config=TechniqueConfig(candidate_count=3)),
        ExecutionContext(tie_provider),
    )
    assert tie_res.status == ExecutionStatus.SUCCEEDED
    assert tie_res.artifacts[2].data["is_tie"] is True
    assert "Tie detected" in (tie_res.termination_reason or "")

    # Creative task rejected
    creative_pir = _pir("Write a poem about stars.", task_category="writing")
    p_creative = FakeProvider(Completion("unused"))
    cr_res = await execute_technique(
        TechniqueId.SELF_CONSISTENCY,
        TechniqueInput(pir=creative_pir),
        ExecutionContext(p_creative),
    )
    assert cr_res.status == ExecutionStatus.UNMET_PREREQUISITE
    assert len(p_creative.calls) == 0


async def test_chain_of_verification_independence_and_external_gate() -> None:
    pir = _pir(
        "Explain TCP handshake and verify steps.",
        task_category="analysis",
        verification_requirements=[
            {
                "text": "verify steps",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    draft_marker = "UNIQUE_DRAFT_TOKEN_XYZ"
    provider = ScriptedProvider(
        [
            Completion(f"Draft: {draft_marker} uses SYN, SYN-ACK, ACK."),
            Completion(
                json.dumps(
                    {
                        "questions": [
                            {
                                "id": "q1",
                                "target_claim": "three-way handshake",
                                "question": "What are the three packets in TCP handshake?",
                            }
                        ]
                    }
                )
            ),
            Completion(
                json.dumps(
                    {
                        "question_id": "q1",
                        "answer": "SYN, SYN-ACK, ACK",
                        "basis": "internal_model_checking",
                    }
                )
            ),
            Completion(
                json.dumps(
                    {
                        "claim_assessments": [
                            {
                                "claim": "SYN, SYN-ACK, ACK",
                                "status": "verified",
                                "note": "Confirmed",
                            }
                        ],
                        "revised_answer": "TCP uses SYN, SYN-ACK, and ACK.",
                    }
                )
            ),
        ]
    )
    res = await execute_technique(
        TechniqueId.CHAIN_OF_VERIFICATION,
        TechniqueInput(pir=pir, config=TechniqueConfig(factored_verification=True)),
        ExecutionContext(provider),
    )
    assert res.status == ExecutionStatus.SUCCEEDED
    assert res.budget.actual_provider_attempts == 4
    # Factored answer call (index 2) must NOT see initial draft!
    assert draft_marker not in provider.calls[2][1]
    assert draft_marker not in provider.calls[2][0]

    # Mandatory external verification without retrieval -> UNSUPPORTED_CAPABILITY
    ext_pir = _pir(
        "Verify current prices from official retailer pages.",
        task_category="research",
        required_external_capabilities=[
            {
                "text": "Access current price listings",
                "source": "inferred",
                "strength": "mandatory",
                "rationale": "Current prices required",
            }
        ],
    )
    p_ext = FakeProvider(Completion("unused"))
    ext_res = await execute_technique(
        TechniqueId.CHAIN_OF_VERIFICATION,
        TechniqueInput(pir=ext_pir),
        ExecutionContext(p_ext),
    )
    assert ext_res.status == ExecutionStatus.UNSUPPORTED_CAPABILITY
    assert len(p_ext.calls) == 0


async def test_self_refine_feedback_and_stopping_conditions() -> None:
    pir = _pir("Write a crisp summary.")
    # Condition 1: stops when no actionable issues remain
    p_clean = ScriptedProvider(
        [
            Completion("Initial clean draft."),
            Completion(
                json.dumps(
                    {
                        "actionable_issues": [],
                        "missing_constraints": [],
                        "stop_recommended": True,
                        "rationale": "Already compliant.",
                    }
                )
            ),
        ]
    )
    r_clean = await execute_technique(
        TechniqueId.SELF_REFINE,
        TechniqueInput(pir=pir, config=TechniqueConfig(max_refinement_iterations=2)),
        ExecutionContext(p_clean),
    )
    assert r_clean.status == ExecutionStatus.SUCCEEDED
    assert r_clean.termination_reason == "no_actionable_issues_remaining"
    assert r_clean.budget.actual_provider_attempts == 2

    # Condition 2: feedback passed to refine, stops on no-change detection
    p_no_change = ScriptedProvider(
        [
            Completion("Draft A"),
            Completion(
                json.dumps(
                    {
                        "actionable_issues": [
                            {
                                "issue": "UNIQUE_FEEDBACK_ISSUE",
                                "target_criterion": "clarity",
                                "suggested_fix": "Tighten wording",
                            }
                        ],
                        "missing_constraints": [],
                        "stop_recommended": False,
                        "rationale": "Can improve",
                    }
                )
            ),
            Completion("Draft A"),
        ]
    )
    r_nc = await execute_technique(
        TechniqueId.SELF_REFINE,
        TechniqueInput(pir=pir, config=TechniqueConfig(max_refinement_iterations=2)),
        ExecutionContext(p_no_change),
    )
    assert r_nc.termination_reason == "no_change_detected"
    assert p_no_change.formats == ["text", "json_object", "text"]
    assert "UNIQUE_FEEDBACK_ISSUE" in p_no_change.calls[2][1]


async def test_context_concurrency_retry_budget_deadline_cancellation_and_missing_usage() -> (
    None
):
    # 1. Concurrent reservation never exceeds max_provider_attempts=3
    slow = SlowConcurrentProvider(delay=0.02)
    ctx_conc = ExecutionContext(
        slow, ExecutionBudget(max_provider_attempts=3, max_candidate_generations=5)
    )
    pir = _pir("Compute 6 * 7.", task_category="analysis")
    res_conc = await execute_technique(
        TechniqueId.SELF_CONSISTENCY,
        TechniqueInput(pir=pir, config=TechniqueConfig(candidate_count=5)),
        ctx_conc,
    )
    assert slow.call_count <= 3
    assert res_conc.budget.actual_provider_attempts <= 3

    # 2. Retry-inclusive budget with GroqProvider (max_provider_attempts=2, retries=1)
    http_calls = 0

    def retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        if http_calls == 1:
            return httpx.Response(503)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Recovered"}}]}
        )

    groq = GroqProvider(
        Settings.model_validate(
            {"api_key": "test-key", "model": "qwen/qwen3.8-27b", "retries": 1}
        ),
        transport=httpx.MockTransport(retry_handler),
        jitter_fn=lambda _: 0.0,
    )
    ctx_retry = ExecutionContext(groq, ExecutionBudget(max_provider_attempts=2))
    res_retry = await execute_technique(
        TechniqueId.DIRECT_PROMPTING, TechniqueInput(pir=pir), ctx_retry
    )
    assert http_calls == 2
    assert res_retry.status == ExecutionStatus.SUCCEEDED
    assert res_retry.budget.actual_provider_attempts == 2
    # Missing usage in response -> reported_total_tokens must remain None, calls_missing_usage == 1
    assert res_retry.budget.reported_total_tokens is None
    assert res_retry.budget.calls_missing_usage == 1

    # 3. Deadline exceeded
    ctx_deadline = ExecutionContext(
        SlowConcurrentProvider(delay=0.2),
        ExecutionBudget(deadline_seconds=0.02, request_timeout_seconds=1.0),
    )
    res_dl = await execute_technique(
        TechniqueId.DIRECT_PROMPTING, TechniqueInput(pir=pir), ctx_deadline
    )
    assert res_dl.status in (
        ExecutionStatus.DEADLINE_EXCEEDED,
        ExecutionStatus.PROVIDER_FAILED,
    )

    # 4. Cancellation
    ctx_cancel = ExecutionContext(FakeProvider(Completion("unused")))
    ctx_cancel.cancel("User aborted")
    res_cancel = await execute_technique(
        TechniqueId.DIRECT_PROMPTING, TechniqueInput(pir=pir), ctx_cancel
    )
    assert res_cancel.status == ExecutionStatus.CANCELLED

    # 5. Malformed intermediate response & provider failure
    p_bad = FakeProvider(Completion("{not json"))
    res_bad = await execute_technique(
        TechniqueId.PLAN_AND_SOLVE,
        TechniqueInput(pir=pir),
        ExecutionContext(p_bad),
    )
    assert res_bad.status == ExecutionStatus.VALIDATION_FAILED

    p_err = FakeProvider(ProviderTimeout("timed out"))
    res_err = await execute_technique(
        TechniqueId.DIRECT_PROMPTING,
        TechniqueInput(pir=pir),
        ExecutionContext(p_err),
    )
    assert res_err.status == ExecutionStatus.PROVIDER_FAILED
    assert res_err.budget.calls_missing_usage == 1


async def test_nine_demonstrations_and_registry_reconciliation() -> None:
    demos = await run_all_demonstrations()
    assert len(demos) == 9
    registry = default_registry()

    for demo in demos:
        assert demo.simulated is True
        assert demo.result.simulated is True
        assert demo.result.status == ExecutionStatus.SUCCEEDED
        assert demo.result.final_output
        defn = registry.get(demo.technique_id)
        calls = demo.result.budget.actual_provider_attempts
        if demo.technique_id in (
            TechniqueId.DYNAMIC_FEW_SHOT,
            TechniqueId.CONTRASTIVE_PROMPTING,
        ):
            # Registry records 0 incremental calls when composed; standalone execution makes 1 call
            assert calls == 1
        else:
            assert defn.estimated_calls_min <= calls <= defn.estimated_calls_max, (
                f"{demo.technique_id}: actual={calls} outside "
                f"{defn.estimated_calls_min}..{defn.estimated_calls_max}"
            )
