import json
from dataclasses import dataclass

from ..pir import PIR, Contract
from ..providers.base import Completion, ProviderError, Usage
from ..routing.registry import TechniqueId
from . import execute_technique
from .context import ExecutionContext
from .contracts import (
    ExampleEntry,
    ExecutionBudget,
    TechniqueConfig,
    TechniqueInput,
    TechniqueResult,
)


class SimulatedDemonstration(Contract):
    technique_id: TechniqueId
    original_task: str
    simulated: bool = True
    disclaimer: str = (
        "Simulated demonstration using scripted FakeProvider responses; "
        "not evidence of live model effectiveness."
    )
    result: TechniqueResult


@dataclass
class _ScriptedFakeProvider:
    responses: list[str]
    name: str = "fake"
    model: str = "simulated-fixture-v1"

    def __post_init__(self) -> None:
        self._iter = iter(self.responses)

    async def complete(
        self, system: str, user: str, schema: dict[str, object]
    ) -> Completion:
        try:
            content = next(self._iter)
        except StopIteration as exc:
            raise ProviderError("Scripted fixture exhausted") from exc
        return Completion(
            content=content,
            usage=Usage(prompt_tokens=120, completion_tokens=60, total_tokens=180),
            attempts=1,
        )


def _make_pir(instruction: str, **overrides: object) -> PIR:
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


async def run_all_demonstrations() -> tuple[SimulatedDemonstration, ...]:
    """Run reproducible simulated demonstrations for all nine implemented techniques."""
    demos: list[tuple[TechniqueId, TechniqueInput, list[str], ExecutionBudget]] = [
        (
            TechniqueId.DIRECT_PROMPTING,
            TechniqueInput(
                pir=_make_pir("Translate 'Good morning' into Spanish."),
            ),
            ["Buenos días."],
            ExecutionBudget(max_provider_attempts=4),
        ),
        (
            TechniqueId.META_PROMPTING,
            TechniqueInput(
                pir=_make_pir(
                    "Summarize release notes in under 80 words.",
                    primary_objective={
                        "text": "Summarize release notes",
                        "source": "explicit",
                        "strength": "mandatory",
                        "rationale": None,
                    },
                    task_complexity="moderate",
                    explicit_constraints=[
                        {
                            "text": "under 80 words",
                            "source": "explicit",
                            "strength": "mandatory",
                            "rationale": None,
                        }
                    ],
                ),
            ),
            [
                json.dumps(
                    {
                        "task_framing": "Produce a concise release summary.",
                        "ordered_guidance": [
                            "Highlight key changes",
                            "Enforce limit: under 80 words",
                        ],
                        "preserved_constraints": ["under 80 words"],
                        "output_format_instructions": "Plain paragraph under 80 words.",
                    }
                ),
                "Release v2.0 introduces faster indexing and reduced memory usage.",
            ],
            ExecutionBudget(max_provider_attempts=4),
        ),
        (
            TechniqueId.DYNAMIC_FEW_SHOT,
            TechniqueInput(
                pir=_make_pir(
                    "Extract vendor and amount as JSON from: 'Paid Orbit 95 USD.'",
                    primary_objective={
                        "text": "Extract vendor and amount as JSON",
                        "source": "explicit",
                        "strength": "mandatory",
                        "rationale": None,
                    },
                    task_category="analysis",
                    output_requirements=[
                        {
                            "text": "JSON",
                            "source": "explicit",
                            "strength": "mandatory",
                            "rationale": None,
                        }
                    ],
                ),
                supplied_examples=(
                    ExampleEntry(
                        id="user-ex-1",
                        task_category="analysis",
                        output_format="json",
                        input_text="Extract vendor and amount as JSON from: 'Paid Acme 50 USD.'",
                        output_text='{"vendor":"Acme","amount_usd":50}',
                        provenance="user_supplied:demo",
                    ),
                ),
            ),
            ['{"vendor":"Orbit","amount_usd":95}'],
            ExecutionBudget(max_provider_attempts=4),
        ),
        (
            TechniqueId.CONTRASTIVE_PROMPTING,
            TechniqueInput(
                pir=_make_pir(
                    "Write a release blurb excluding internal ticket IDs.",
                    primary_objective={
                        "text": "Write a release blurb",
                        "source": "explicit",
                        "strength": "mandatory",
                        "rationale": None,
                    },
                    explicit_constraints=[
                        {
                            "text": "excluding internal ticket IDs",
                            "source": "explicit",
                            "strength": "mandatory",
                            "rationale": None,
                        }
                    ],
                ),
            ),
            ["Dark mode and CSV export are now available for all workspace users."],
            ExecutionBudget(max_provider_attempts=4),
        ),
        (
            TechniqueId.LEAST_TO_MOST,
            TechniqueInput(
                pir=_make_pir(
                    "Compute 12 * 4, then add 15, and explain the result.",
                    task_category="analysis",
                    task_complexity="complex",
                    instructions=[
                        {
                            "text": "Compute 12 * 4",
                            "source": "explicit",
                            "strength": "mandatory",
                            "rationale": None,
                        },
                        {
                            "text": "add 15",
                            "source": "explicit",
                            "strength": "mandatory",
                            "rationale": None,
                        },
                    ],
                ),
            ),
            [
                json.dumps(
                    {
                        "subproblems": [
                            {
                                "id": "s1",
                                "question": "Compute 12 * 4",
                                "depends_on": [],
                            },
                            {
                                "id": "s2",
                                "question": "Add 15 to the result of s1",
                                "depends_on": ["s1"],
                            },
                        ]
                    }
                ),
                json.dumps(
                    {
                        "subproblem_id": "s1",
                        "answer": "48",
                        "summary": "12 multiplied by 4 equals 48.",
                    }
                ),
                json.dumps(
                    {
                        "subproblem_id": "s2",
                        "answer": "63",
                        "summary": "Adding 15 to 48 gives 63.",
                    }
                ),
                "12 * 4 = 48, and 48 + 15 = 63.",
            ],
            ExecutionBudget(max_provider_attempts=6),
        ),
        (
            TechniqueId.PLAN_AND_SOLVE,
            TechniqueInput(
                pir=_make_pir(
                    "Design a Python LRU cache class with capacity limit.",
                    task_category="software_engineering",
                    task_complexity="moderate",
                    explicit_constraints=[
                        {
                            "text": "capacity limit",
                            "source": "explicit",
                            "strength": "mandatory",
                            "rationale": None,
                        }
                    ],
                ),
            ),
            [
                json.dumps(
                    {
                        "variables_and_inputs": ["capacity: int"],
                        "ordered_steps": [
                            "Use OrderedDict for O(1) eviction",
                            "Enforce capacity limit on put()",
                        ],
                        "constraint_checks": ["Verify capacity limit is enforced"],
                    }
                ),
                "from collections import OrderedDict\nclass LRUCache:\n    ...",
            ],
            ExecutionBudget(max_provider_attempts=4),
        ),
        (
            TechniqueId.SELF_CONSISTENCY,
            TechniqueInput(
                pir=_make_pir(
                    "Calculate 17 * 24.",
                    task_category="analysis",
                    task_complexity="moderate",
                ),
                config=TechniqueConfig(candidate_count=3, temperature=0.7),
            ),
            [
                json.dumps(
                    {
                        "reasoning_summary": "17 * 20 = 340, 17 * 4 = 68, sum = 408",
                        "final_answer": "408",
                    }
                ),
                json.dumps(
                    {
                        "reasoning_summary": "10 * 24 + 7 * 24 = 240 + 168 = 408",
                        "final_answer": "408.0",
                    }
                ),
                json.dumps(
                    {
                        "reasoning_summary": "Arithmetic slip",
                        "final_answer": "418",
                    }
                ),
            ],
            ExecutionBudget(max_provider_attempts=5),
        ),
        (
            TechniqueId.CHAIN_OF_VERIFICATION,
            TechniqueInput(
                pir=_make_pir(
                    "List two properties of HTTP/2 and verify consistency.",
                    task_category="analysis",
                    task_complexity="moderate",
                    verification_requirements=[
                        {
                            "text": "verify consistency",
                            "source": "explicit",
                            "strength": "mandatory",
                            "rationale": None,
                        }
                    ],
                ),
                config=TechniqueConfig(factored_verification=True),
            ),
            [
                "HTTP/2 supports stream multiplexing and HPACK header compression.",
                json.dumps(
                    {
                        "questions": [
                            {
                                "id": "q1",
                                "target_claim": "stream multiplexing",
                                "question": "Does HTTP/2 support multiplexing over one TCP connection?",
                            },
                            {
                                "id": "q2",
                                "target_claim": "HPACK compression",
                                "question": "Does HTTP/2 use HPACK for header compression?",
                            },
                        ]
                    }
                ),
                json.dumps(
                    {
                        "question_id": "q1",
                        "answer": "Yes, HTTP/2 multiplexes concurrent streams over a single TCP connection.",
                        "basis": "internal_model_checking",
                    }
                ),
                json.dumps(
                    {
                        "question_id": "q2",
                        "answer": "Yes, RFC 7541 specifies HPACK header compression for HTTP/2.",
                        "basis": "internal_model_checking",
                    }
                ),
                json.dumps(
                    {
                        "claim_assessments": [
                            {
                                "claim": "stream multiplexing",
                                "status": "verified",
                                "note": "Consistent with RFC 9113.",
                            },
                            {
                                "claim": "HPACK header compression",
                                "status": "verified",
                                "note": "Consistent with RFC 7541.",
                            },
                        ],
                        "revised_answer": "HTTP/2 provides single-connection stream multiplexing and HPACK header compression.",
                    }
                ),
            ],
            ExecutionBudget(max_provider_attempts=8),
        ),
        (
            TechniqueId.SELF_REFINE,
            TechniqueInput(
                pir=_make_pir(
                    "Write a concise security checklist in two bullets.",
                    task_category="writing",
                    task_complexity="moderate",
                    explicit_constraints=[
                        {
                            "text": "two bullets",
                            "source": "explicit",
                            "strength": "mandatory",
                            "rationale": None,
                        }
                    ],
                    success_criteria=[
                        {
                            "text": "Exactly two concise bullet points",
                            "source": "inferred",
                            "strength": "mandatory",
                            "rationale": "Explicit format limit",
                        }
                    ],
                ),
                config=TechniqueConfig(max_refinement_iterations=2),
            ),
            [
                "- Rotate API keys regularly.\n- Enable TLS.\n- Audit access logs.",
                json.dumps(
                    {
                        "actionable_issues": [
                            {
                                "issue": "Draft has 3 bullets instead of two bullets.",
                                "target_criterion": "two bullets",
                                "suggested_fix": "Merge into exactly two bullets.",
                            }
                        ],
                        "missing_constraints": [],
                        "stop_recommended": False,
                        "rationale": "Bullet count mismatch.",
                    }
                ),
                "- Rotate API keys regularly and audit access logs.\n- Enforce TLS on all endpoints.",
                json.dumps(
                    {
                        "actionable_issues": [],
                        "missing_constraints": [],
                        "stop_recommended": True,
                        "rationale": "Meets two-bullet constraint.",
                    }
                ),
            ],
            ExecutionBudget(max_provider_attempts=8),
        ),
    ]

    results: list[SimulatedDemonstration] = []
    for tech_id, tech_input, replies, budget in demos:
        ctx = ExecutionContext(_ScriptedFakeProvider(replies), budget=budget)
        res = await execute_technique(tech_id, tech_input, ctx)
        results.append(
            SimulatedDemonstration(
                technique_id=tech_id,
                original_task=tech_input.pir.original_instruction,
                result=res,
            )
        )
    return tuple(results)
