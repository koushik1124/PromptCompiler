import json
from dataclasses import dataclass

from ..engine.contracts import ExampleEntry, ExecutionBudget
from ..pir import Contract
from ..providers.base import (
    Completion,
    FakeProvider,
    GenerationOptions,
    ProviderServerError,
    Usage,
)
from ..routing.applicability import RoutingConfig
from .plan import ServerSecurityLimits
from .service import ExecuteRequest, ExecuteResponse, PromptCompilerService

SIMULATED_LABEL = "SIMULATED_FAKE_PROVIDER_OUTPUT"


class SimulationFakeProvider(FakeProvider):
    """Inspectable FakeProvider routing stage schemas/prompts to deterministic simulated JSON."""

    def __init__(
        self,
        dispatcher: dict[str, object] | None = None,
        *,
        responses: list[str] | None = None,
        default_text: str = "",
        model_id: str = "qwen/qwen3.8-27b",
    ) -> None:
        super().__init__(Completion(content=default_text or "{}"))
        self.model = model_id
        self._dispatcher = dispatcher or {}
        self._responses = list(responses) if responses else []
        self._default_text = default_text

    async def complete(
        self,
        system: str,
        user: str,
        schema: dict[str, object] | None = None,
        *,
        options: GenerationOptions | None = None,
    ) -> Completion:
        self.calls.append((system, user, schema or {}))
        self.call_options.append(options)
        schema_title = str((schema or {}).get("title", ""))
        if self._responses:
            content = self._responses.pop(0)
        else:
            content = self._default_text or "{}"
            matched = False
            if schema_title and schema_title in self._dispatcher:
                val = self._dispatcher[schema_title]
                content = (
                    str(val(len(self.calls), system, user))
                    if callable(val)
                    else str(val)
                )
                matched = True
            if not matched:
                for key, val in self._dispatcher.items():
                    if key in system or key in user:
                        content = (
                            str(val(len(self.calls), system, user))
                            if callable(val)
                            else str(val)
                        )
                        break
        return Completion(
            content=content,
            attempts=1,
            usage=Usage(prompt_tokens=180, completion_tokens=90, total_tokens=270),
        )


def _extraction_json(
    *,
    objective: str,
    category: str,
    complexity: str,
    instructions: list[dict[str, object]] | None = None,
    inputs: list[dict[str, object]] | None = None,
    context: list[str] | None = None,
    explicit_constraints: list[dict[str, object]] | None = None,
    output_requirements: list[dict[str, object]] | None = None,
    ambiguities: list[dict[str, object]] | None = None,
    contradictions: list[dict[str, object]] | None = None,
    verification_requirements: list[dict[str, object]] | None = None,
    required_external_capabilities: list[dict[str, object]] | None = None,
) -> str:
    payload = {
        "primary_objective": {
            "text": objective,
            "source": "explicit",
            "strength": "mandatory",
            "rationale": None,
        },
        "secondary_objectives": [],
        "instructions": instructions
        or [
            {
                "text": objective,
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
        "task_category": category,
        "task_complexity": complexity,
        "input_requirements": inputs or [],
        "available_context": context or [],
        "explicit_constraints": explicit_constraints or [],
        "inferred_constraints": [],
        "output_requirements": output_requirements or [],
        "success_criteria": [],
        "ambiguities": ambiguities or [],
        "contradictions": contradictions or [],
        "assumptions": [],
        "verification_requirements": verification_requirements or [],
        "required_external_capabilities": required_external_capabilities or [],
        "execution_budget_preferences": [],
    }
    return json.dumps(payload)


class DemonstrationRecord(Contract):
    demo_id: str
    title: str
    simulated_label: str = SIMULATED_LABEL
    instruction: str
    response: ExecuteResponse


@dataclass(frozen=True)
class _DemoSpec:
    demo_id: str
    title: str
    request: ExecuteRequest
    provider: FakeProvider
    cancel_before_exec: bool = False


def _build_demo_specs() -> tuple[_DemoSpec, ...]:
    # 1. Simple translation using Direct Prompting
    d1_instr = (
        "Translate the greeting 'Hello, how are you today?' into French politely."
    )
    demo1_ext = _extraction_json(
        objective="Translate the greeting 'Hello, how are you today?' into French",
        category="other",
        complexity="simple",
        explicit_constraints=[],
    )
    demo1_provider = SimulationFakeProvider(
        dispatcher={"JSON Schema": demo1_ext},
        default_text="Bonjour, comment allez-vous aujourd'hui ?",
    )

    # 2. Structured extraction using Dynamic Few-Shot and Contrastive Prompting
    d2_ctx = 'Example: "Widget $19" -> {"product":"Widget","price":19}'
    d2_instr = (
        f"Extract product and price as JSON from: Mechanical Keyboard costs $129. "
        f"Return valid JSON object with keys product and price. {d2_ctx}"
    )
    demo2_ext = _extraction_json(
        objective="Extract product and price as JSON",
        category="analysis",
        complexity="simple",
        context=[d2_ctx],
        output_requirements=[
            {
                "text": "Return valid JSON object with keys product and price.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    demo2_provider = SimulationFakeProvider(
        dispatcher={"Extraction": demo2_ext},
        default_text=json.dumps({"product": "Mechanical Keyboard", "price": 129}),
    )

    # 3. Software design using Meta-Prompting and Plan-and-Solve
    d3_instr = (
        "Design an idempotent payment webhook consumer service with HMAC signature checking, "
        "deduplication store, and bounded retry handling. "
        "Reject invalid HMAC signatures. Guarantee idempotency per event_id. "
        "Include bounded exponential backoff."
    )
    demo3_ext = _extraction_json(
        objective="Design an idempotent payment webhook consumer service",
        category="software_engineering",
        complexity="complex",
        instructions=[
            {
                "text": "Design an idempotent payment webhook consumer service with HMAC signature checking, deduplication store, and bounded retry handling.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
        explicit_constraints=[
            {
                "text": "Reject invalid HMAC signatures.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            {
                "text": "Guarantee idempotency per event_id.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            {
                "text": "Include bounded exponential backoff.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
        ],
    )
    demo3_meta = json.dumps(
        {
            "task_framing": "Act as a distributed systems architect designing idempotent payment webhooks.",
            "ordered_guidance": [
                "Check HMAC-SHA256 signature before payload parsing.",
                "Enforce event_id deduplication with transactional uniqueness.",
                "Apply bounded exponential backoff and dead-letter queue handling.",
            ],
            "preserved_constraints": [
                "Reject invalid HMAC signatures.",
                "Guarantee idempotency per event_id.",
                "Include bounded exponential backoff.",
            ],
            "output_format_instructions": "Return structured architecture sections clearly.",
        }
    )
    demo3_plan = json.dumps(
        {
            "variables_and_inputs": ["webhook_secret", "event_id", "retry_policy"],
            "ordered_steps": [
                "Check incoming HMAC-SHA256 signature header before parsing body.",
                "Insert event_id into an atomic deduplication table and skip duplicates.",
                "Retry transient failures with bounded exponential backoff to a DLQ.",
            ],
            "constraint_checks": [
                "Reject invalid HMAC signatures.",
                "Guarantee idempotency per event_id.",
                "Include bounded exponential backoff.",
            ],
        }
    )
    demo3_provider = SimulationFakeProvider(
        dispatcher={
            "Extraction": demo3_ext,
            "MetaPromptArtifact": demo3_meta,
            "ExecutionPlanArtifact": demo3_plan,
        },
        default_text=(
            "Architecture Design:\n"
            "1. Verify HMAC-SHA256 signature and reject invalid payloads with HTTP 401.\n"
            "2. Persist event_id with UNIQUE constraint for strict idempotency.\n"
            "3. Retry transient failures with bounded exponential backoff to a DLQ."
        ),
    )

    # 4. Mathematical reasoning using Self-Consistency composition
    d4_instr = (
        "Calculate exact numerical USD total for 40 GPU-hours at $2.50/hr plus 10 CPU-hours at $0.50/hr with 10% discount. "
        "Calculate the exact numerical USD cost. Show arithmetic before exact numerical total. "
        "Output exact numerical value."
    )
    demo4_ext = _extraction_json(
        objective="Calculate the exact numerical USD cost",
        category="analysis",
        complexity="moderate",
        instructions=[
            {
                "text": "Calculate the exact numerical USD cost",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            {
                "text": "Show arithmetic before exact numerical total.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
        ],
        output_requirements=[
            {
                "text": "Output exact numerical value.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    demo4_decomp = json.dumps(
        {
            "subproblems": [
                {
                    "id": "s1",
                    "question": "Compute GPU subtotal 40*2.50",
                    "depends_on": [],
                },
                {
                    "id": "s2",
                    "question": "Compute discounted total using s1",
                    "depends_on": ["s1"],
                },
            ]
        }
    )
    demo4_plan = json.dumps(
        {
            "variables_and_inputs": ["gpu_cost=100", "cpu_cost=5", "discount=0.10"],
            "ordered_steps": [
                "Compute GPU and CPU subtotals.",
                "Apply 10% discount to combined subtotal.",
            ],
            "constraint_checks": ["Check (100 + 5) * 0.90 = 94.50"],
        }
    )
    demo4_sub = json.dumps(
        {
            "subproblem_id": "s1",
            "answer": "GPU subtotal=$100, CPU subtotal=$5, discounted=$94.50",
            "summary": "Arithmetic verified step-by-step.",
        }
    )
    demo4_cand = json.dumps(
        {
            "reasoning_summary": "GPU subtotal is $100, CPU subtotal is $5, 10% off $105 is $94.50.",
            "final_answer": "$94.50",
        }
    )
    demo4_provider = SimulationFakeProvider(
        dispatcher={
            "Extraction": demo4_ext,
            "DecompositionPlan": demo4_decomp,
            "SubproblemSolution": demo4_sub,
            "ExecutionPlanArtifact": demo4_plan,
            "CandidateAnswer": demo4_cand,
        },
        default_text=demo4_cand,
    )

    # 5. Cinematic storyboard using Meta-Prompting, Contrastive Prompting, and Self-Refine
    d5_instr = (
        "Write a 3-shot rainy neon alley storyboard scene. "
        "Reason about lighting continuity across shots. "
        "Must not include Sony or ARRI. "
        "Return valid JSON array under 120 words. "
        "JSON array with keys shot, framing, lighting."
    )
    demo5_ext = _extraction_json(
        objective="Write a 3-shot rainy neon alley storyboard scene",
        category="creative_video",
        complexity="complex",
        instructions=[
            {
                "text": "Reason about lighting continuity across shots.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
        explicit_constraints=[
            {
                "text": "Must not include Sony or ARRI.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
            {
                "text": "Return valid JSON array under 120 words.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            },
        ],
        output_requirements=[
            {
                "text": "JSON array with keys shot, framing, lighting.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    demo5_meta = json.dumps(
        {
            "task_framing": "Act as a cinematography director producing a cohesive 3-shot JSON storyboard.",
            "ordered_guidance": ["Shot 1 wide", "Shot 2 mid", "Shot 3 close"],
            "preserved_constraints": [
                "Must not include Sony or ARRI.",
                "Return valid JSON array under 120 words.",
                "JSON array with keys shot, framing, lighting.",
            ],
            "output_format_instructions": "Return valid JSON array with keys shot, framing, lighting.",
        }
    )
    demo5_plan = json.dumps(
        {
            "variables_and_inputs": ["3 shots", "neon lighting continuity"],
            "ordered_steps": [
                "Wide establishing shot",
                "Mid silhouette",
                "Close umbrella glint",
            ],
            "constraint_checks": [
                "Must not include Sony or ARRI.",
                "Return valid JSON array under 120 words.",
                "JSON array with keys shot, framing, lighting.",
            ],
        }
    )
    demo5_draft = json.dumps(
        [
            {"shot": 1, "framing": "Wide", "lighting": "Neon puddle reflections"},
            {"shot": 2, "framing": "Medium", "lighting": "Backlit rain silhouette"},
            {"shot": 3, "framing": "Close", "lighting": "Amber neon glint on umbrella"},
        ]
    )
    demo5_feedback = json.dumps(
        {
            "actionable_issues": [],
            "missing_constraints": [],
            "stop_recommended": True,
            "rationale": "Draft complies with 3-shot JSON format, word limit, and exclusion rule.",
        }
    )
    demo5_provider = SimulationFakeProvider(
        dispatcher={
            "Extraction": demo5_ext,
            "MetaPromptArtifact": demo5_meta,
            "ExecutionPlanArtifact": demo5_plan,
            "RefinementFeedback": demo5_feedback,
        },
        default_text=demo5_draft,
    )

    # 6. Supplied-context verification using Chain-of-Verification
    d6_ctx = "Release Policy: Canary rollout must run 24 hours; rollback threshold is error rate > 1.5%."
    d6_instr = (
        f"Summarize release policy rules from supplied document. "
        f"Verify every numeric threshold strictly against the supplied document. {d6_ctx}"
    )
    demo6_ext = _extraction_json(
        objective="Summarize release policy rules",
        category="research",
        complexity="simple",
        context=[d6_ctx],
        verification_requirements=[
            {
                "text": "Verify every numeric threshold strictly against the supplied document.",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )
    demo6_qs = json.dumps(
        {
            "questions": [
                {
                    "id": "q1",
                    "target_claim": "Canary duration is 24 hours",
                    "question": "How long must canary rollout run?",
                },
                {
                    "id": "q2",
                    "target_claim": "Rollback triggers above 1.5% error rate",
                    "question": "What error rate triggers rollback?",
                },
            ]
        }
    )
    demo6_rev = json.dumps(
        {
            "claim_assessments": [
                {
                    "claim": "Canary duration is 24 hours",
                    "status": "verified",
                    "note": "Matches 24 hours.",
                },
                {
                    "claim": "Rollback triggers above 1.5% error rate",
                    "status": "verified",
                    "note": "Matches > 1.5%.",
                },
            ],
            "revised_answer": "Verified Summary: Canary rollout lasts 24 hours and triggers rollback above 1.5% error rate.",
        }
    )

    def _cove_answer(_call_idx: int, _sys: str, usr: str) -> str:
        if "q1" in usr:
            return json.dumps(
                {
                    "question_id": "q1",
                    "answer": "24 hours per supplied Release Policy.",
                    "basis": "supplied_context_check",
                }
            )
        return json.dumps(
            {
                "question_id": "q2",
                "answer": "Error rate > 1.5% per supplied Release Policy.",
                "basis": "supplied_context_check",
            }
        )

    demo6_provider = SimulationFakeProvider(
        dispatcher={
            "Extraction": demo6_ext,
            "VerificationPlan": demo6_qs,
            "VerificationAnswer": _cove_answer,
            "VerificationRevision": demo6_rev,
        },
        default_text="Initial draft: Canary runs 24 hours with 1.5% error threshold.",
    )

    # Edge / Failure demonstrations:
    f1_instr = "Refactor the source file content."
    f1_ext = _extraction_json(
        objective="Refactor the source file content",
        category="software_engineering",
        complexity="moderate",
        inputs=[
            {
                "text": "source file content",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
                "availability": "missing",
            }
        ],
        ambiguities=[
            {
                "category": "missing_context",
                "detail": "Source module code is not provided.",
                "blocking": True,
                "question": "Which source file or code snippet should be refactored?",
            }
        ],
    )

    f2_instr = "Write product overview. Respond in one sentence and produce a 10-page exhaustive report."
    f2_ext = _extraction_json(
        objective="Write product overview",
        category="writing",
        complexity="simple",
        ambiguities=[
            {
                "category": "conflicting_requirements",
                "detail": "Requested both single-sentence brevity and a 10-page report.",
                "blocking": True,
                "question": "Do you want a single-sentence overview or a 10-page report?",
            }
        ],
        contradictions=[
            {
                "first": "Respond in one sentence",
                "second": "produce a 10-page exhaustive report",
                "explanation": "Length requirements are mutually exclusive.",
            }
        ],
    )

    f4_instr = "Verify live external market prices from Bloomberg via live external web search retrieval."
    f4_ext = _extraction_json(
        objective="Verify live external market prices from Bloomberg",
        category="research",
        complexity="moderate",
        verification_requirements=[
            {
                "text": "Verify live external market prices from Bloomberg",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
        required_external_capabilities=[
            {
                "text": "live external web search retrieval",
                "source": "explicit",
                "strength": "mandatory",
                "rationale": None,
            }
        ],
    )

    class _FailingSecondCallProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__(Completion(content="{}"))
            self.model = "qwen/qwen3.8-27b"

        async def complete(
            self,
            system: str,
            user: str,
            schema: dict[str, object],
            *,
            options: GenerationOptions | None = None,
        ) -> Completion:
            self.calls.append((system, user, schema))
            self.call_options.append(options)
            if len(self.calls) == 1:
                return Completion(
                    content=demo1_ext,
                    attempts=1,
                    usage=Usage(
                        prompt_tokens=150, completion_tokens=80, total_tokens=230
                    ),
                )
            raise ProviderServerError("Simulated HTTP 503 during generation")

    return (
        _DemoSpec(
            demo_id="demo-01-direct-translation",
            title="Simple translation using Direct Prompting",
            request=ExecuteRequest(instruction=d1_instr),
            provider=demo1_provider,
        ),
        _DemoSpec(
            demo_id="demo-02-fewshot-contrastive",
            title="Structured extraction using Dynamic Few-Shot and Contrastive Prompting",
            request=ExecuteRequest(
                instruction=d2_instr,
                supplied_examples=(
                    ExampleEntry(
                        id="ex-price-1",
                        task_category="analysis",
                        output_format="json",
                        input_text="Extract product and price from: USB Hub costs $25",
                        output_text='{"product":"USB Hub","price":25}',
                        provenance="supplied",
                    ),
                ),
            ),
            provider=demo2_provider,
        ),
        _DemoSpec(
            demo_id="demo-03-meta-plan-and-solve",
            title="Software design using Meta-Prompting and Plan-and-Solve",
            request=ExecuteRequest(
                instruction=d3_instr,
                routing_config=RoutingConfig(
                    max_refinement_iterations=0, max_model_calls=12
                ),
                execution_budget=ExecutionBudget(max_provider_attempts=12),
            ),
            provider=demo3_provider,
        ),
        _DemoSpec(
            demo_id="demo-04-self-consistency-math",
            title="Mathematical reasoning using Self-Consistency composition",
            request=ExecuteRequest(
                instruction=d4_instr,
                routing_config=RoutingConfig(
                    max_candidate_generations=3,
                    max_refinement_iterations=0,
                    max_model_calls=15,
                ),
                execution_budget=ExecutionBudget(max_provider_attempts=15),
            ),
            provider=demo4_provider,
        ),
        _DemoSpec(
            demo_id="demo-05-meta-contrastive-self-refine",
            title="Cinematic storyboard using Meta-Prompting, Contrastive Prompting, and Self-Refine",
            request=ExecuteRequest(
                instruction=d5_instr,
                routing_config=RoutingConfig(
                    max_refinement_iterations=1, max_model_calls=15
                ),
                execution_budget=ExecutionBudget(max_provider_attempts=15),
            ),
            provider=demo5_provider,
        ),
        _DemoSpec(
            demo_id="demo-06-cove-supplied-context",
            title="Supplied-context verification using Chain-of-Verification",
            request=ExecuteRequest(
                instruction=d6_instr,
                context=(d6_ctx,),
                routing_config=RoutingConfig(
                    max_refinement_iterations=0, max_model_calls=10
                ),
                execution_budget=ExecutionBudget(max_provider_attempts=10),
            ),
            provider=demo6_provider,
        ),
        _DemoSpec(
            demo_id="demo-07-missing-input",
            title="Missing mandatory input gated before planning",
            request=ExecuteRequest(instruction=f1_instr),
            provider=SimulationFakeProvider(default_text=f1_ext),
        ),
        _DemoSpec(
            demo_id="demo-08-contradictory-instructions",
            title="Contradictory requirements halted for clarification",
            request=ExecuteRequest(instruction=f2_instr),
            provider=SimulationFakeProvider(default_text=f2_ext),
        ),
        _DemoSpec(
            demo_id="demo-09-insufficient-budget",
            title="Insufficient budget detected before execution",
            request=ExecuteRequest(
                instruction=d4_instr,
                routing_config=RoutingConfig(
                    max_candidate_generations=3, max_model_calls=2
                ),
                execution_budget=ExecutionBudget(max_provider_attempts=2),
            ),
            provider=SimulationFakeProvider(default_text=demo4_ext),
        ),
        _DemoSpec(
            demo_id="demo-10-unsupported-external-verification",
            title="Unsupported live external verification rejected explicitly",
            request=ExecuteRequest(
                instruction=f4_instr,
                routing_config=RoutingConfig(
                    available_capabilities=("web_search",), max_model_calls=12
                ),
                execution_budget=ExecutionBudget(max_provider_attempts=12),
            ),
            provider=SimulationFakeProvider(default_text=f4_ext),
        ),
        _DemoSpec(
            demo_id="demo-11-provider-failure",
            title="Provider HTTP 503 failure during execution",
            request=ExecuteRequest(instruction=d1_instr),
            provider=_FailingSecondCallProvider(),
        ),
        _DemoSpec(
            demo_id="demo-12-cancellation",
            title="Pre-cancelled ExecutionContext aborts safely",
            request=ExecuteRequest(instruction=d1_instr),
            provider=SimulationFakeProvider(default_text=demo1_ext),
            cancel_before_exec=True,
        ),
    )


async def run_all_demonstrations() -> tuple[DemonstrationRecord, ...]:
    """Run all 12 reproducible simulated demonstrations using deterministic FakeProviders."""
    service = PromptCompilerService(server_limits=ServerSecurityLimits())
    out: list[DemonstrationRecord] = []
    for spec in _build_demo_specs():
        ctx = service.create_execution_context(spec.request, spec.provider)
        if spec.cancel_before_exec:
            ctx.cancel("Cancelled by caller before execution")
        res = await service.execute(spec.request, spec.provider, ctx=ctx)
        out.append(
            DemonstrationRecord(
                demo_id=spec.demo_id,
                title=spec.title,
                instruction=spec.request.instruction,
                response=res,
            )
        )
    return tuple(out)
