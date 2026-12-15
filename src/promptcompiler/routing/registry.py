from enum import StrEnum

from ..pir import Contract


class TechniqueId(StrEnum):
    DIRECT_PROMPTING = "direct_prompting"
    META_PROMPTING = "meta_prompting"
    DYNAMIC_FEW_SHOT = "dynamic_few_shot"
    CONTRASTIVE_PROMPTING = "contrastive_prompting"
    LEAST_TO_MOST = "least_to_most"
    PLAN_AND_SOLVE = "plan_and_solve"
    SELF_CONSISTENCY = "self_consistency"
    CHAIN_OF_VERIFICATION = "chain_of_verification"
    SELF_REFINE = "self_refine"


class ExecutionKind(StrEnum):
    SINGLE_PROMPT_TRANSFORMATION = "single_prompt_transformation"
    MULTI_STAGE_METHODOLOGY = "multi_stage_methodology"


class ImplementationStatus(StrEnum):
    REGISTERED_UNIMPLEMENTED = "registered_unimplemented"
    IMPLEMENTED_INDIVIDUAL = "implemented_individual"


class TechniqueDefinition(Contract):
    id: TechniqueId
    version: str
    name: str
    execution_kind: ExecutionKind
    methodology_description: str
    applicable_characteristics: tuple[str, ...]
    required_inputs: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    prerequisites: tuple[str, ...]
    incompatible_with: tuple[TechniqueId, ...]
    incompatible_conditions: tuple[str, ...]
    dependencies: tuple[TechniqueId, ...]
    estimated_calls_min: int
    estimated_calls_max: int
    estimated_token_overhead_min: int
    estimated_token_overhead_max: int
    known_limitations: tuple[str, ...]
    research_references: tuple[str, ...]
    implementation_status: ImplementationStatus = (
        ImplementationStatus.IMPLEMENTED_INDIVIDUAL
    )


class TechniqueRegistry:
    """Extensible registry of prompting techniques with cycle and consistency validation."""

    def __init__(self, definitions: tuple[TechniqueDefinition, ...]) -> None:
        by_id: dict[TechniqueId, TechniqueDefinition] = {}
        for item in definitions:
            if item.id in by_id:
                raise ValueError(f"Duplicate technique id: {item.id}")
            if item.estimated_calls_min < 0 or (
                item.estimated_calls_max < item.estimated_calls_min
            ):
                raise ValueError(f"Invalid call estimate range for {item.id}")
            if item.estimated_token_overhead_min < 0 or (
                item.estimated_token_overhead_max < item.estimated_token_overhead_min
            ):
                raise ValueError(f"Invalid token estimate range for {item.id}")
            by_id[item.id] = item
        self._by_id = by_id
        self._validate_graph()

    def _validate_graph(self) -> None:
        for tid, item in self._by_id.items():
            for dep in item.dependencies:
                if dep not in self._by_id:
                    raise ValueError(f"Unknown dependency {dep} on {tid}")
                if dep == tid:
                    raise ValueError(f"Self-dependency on {tid}")
                if dep in item.incompatible_with:
                    raise ValueError(
                        f"Technique {tid} cannot both depend on and be incompatible with {dep}"
                    )
            for incompat in item.incompatible_with:
                if incompat not in self._by_id:
                    raise ValueError(f"Unknown incompatibility {incompat} on {tid}")
                if incompat == tid:
                    raise ValueError(f"Self-incompatibility on {tid}")
        cycles = self.detect_dependency_cycles()
        if cycles:
            raise ValueError(f"Dependency cycle detected: {cycles}")

    def detect_dependency_cycles(self) -> list[list[TechniqueId]]:
        """Return any cycles in the technique dependency graph via three-color DFS."""
        state: dict[TechniqueId, int] = {}  # 0=unvisited, 1=visiting, 2=done
        stack: list[TechniqueId] = []
        cycles: list[list[TechniqueId]] = []

        def dfs(node: TechniqueId) -> None:
            state[node] = 1
            stack.append(node)
            for dep in self._by_id[node].dependencies:
                dep_state = state.get(dep, 0)
                if dep_state == 1:
                    idx = stack.index(dep)
                    cycles.append([*stack[idx:], dep])
                elif dep_state == 0:
                    dfs(dep)
            stack.pop()
            state[node] = 2

        for tid in self._by_id:
            if state.get(tid, 0) == 0:
                dfs(tid)
        return cycles

    def all(self) -> tuple[TechniqueDefinition, ...]:
        return tuple(self._by_id.values())

    def get(self, technique_id: TechniqueId) -> TechniqueDefinition:
        return self._by_id[technique_id]

    def __len__(self) -> int:
        return len(self._by_id)


DEFAULT_TECHNIQUES: tuple[TechniqueDefinition, ...] = (
    TechniqueDefinition(
        id=TechniqueId.DIRECT_PROMPTING,
        version="1.0",
        name="Direct Prompting",
        execution_kind=ExecutionKind.SINGLE_PROMPT_TRANSFORMATION,
        methodology_description=(
            "Constructs a single clear instruction preserving all explicit user "
            "objectives, context, and constraints without intermediate decomposition, "
            "multi-candidate sampling, or post-hoc refinement loops."
        ),
        applicable_characteristics=(
            "simple_or_self_contained_task",
            "no_multi_stage_decomposition_required",
            "no_mandatory_multi_pass_verification",
        ),
        required_inputs=("primary_objective",),
        required_capabilities=(),
        prerequisites=("Clear non-conflicting objective",),
        incompatible_with=(
            TechniqueId.LEAST_TO_MOST,
            TechniqueId.PLAN_AND_SOLVE,
            TechniqueId.SELF_CONSISTENCY,
            TechniqueId.CHAIN_OF_VERIFICATION,
            TechniqueId.SELF_REFINE,
        ),
        incompatible_conditions=(
            "task_requires_multi_step_decomposition",
            "task_requires_explicit_verification_stage",
            "blocking_ambiguity_or_contradiction",
        ),
        dependencies=(),
        estimated_calls_min=1,
        estimated_calls_max=1,
        estimated_token_overhead_min=0,
        estimated_token_overhead_max=200,
        known_limitations=(
            "Lacks structured decomposition for complex multi-step dependencies.",
            "Does not perform independent claim verification or iterative refinement.",
        ),
        research_references=(),
    ),
    TechniqueDefinition(
        id=TechniqueId.META_PROMPTING,
        version="1.0",
        name="Meta-Prompting",
        execution_kind=ExecutionKind.MULTI_STAGE_METHODOLOGY,
        methodology_description=(
            "Two-stage model-assisted prompt scaffolding: generates structured "
            "task-specific instructions, validates mandatory constraint preservation, "
            "and executes under an immutable Protected Constraint Envelope (1 scaffold "
            "prep call + shared execution call; 2 calls standalone)."
        ),
        applicable_characteristics=(
            "moderate_or_complex_task",
            "structured_output_or_rich_constraints",
            "specialized_domain_scaffolding",
        ),
        required_inputs=("primary_objective",),
        required_capabilities=(),
        prerequisites=(
            "Non-trivial task specification benefiting from custom scaffolding",
        ),
        incompatible_with=(),
        incompatible_conditions=("trivial_self_contained_task",),
        dependencies=(),
        estimated_calls_min=2,
        estimated_calls_max=2,
        estimated_token_overhead_min=450,
        estimated_token_overhead_max=1300,
        known_limitations=(
            "Adds token overhead without guaranteed gains on simple tasks.",
            "Template rewriting risks dropping edge constraints unless verified.",
        ),
        research_references=(
            "Suzgun & Kalai (2024), Meta-Prompting: Enhancing Language Models with Task-Agnostic Scaffolding",
        ),
    ),
    TechniqueDefinition(
        id=TechniqueId.DYNAMIC_FEW_SHOT,
        version="1.0",
        name="Dynamic Few-Shot Prompting",
        execution_kind=ExecutionKind.SINGLE_PROMPT_TRANSFORMATION,
        methodology_description=(
            "Selects and embeds relevant input-output demonstrations supplied in "
            "available context or provided inputs into the execution prompt to "
            "anchor format and domain conventions."
        ),
        applicable_characteristics=(
            "structured_output_or_pattern_following",
            "supplied_demonstration_examples",
        ),
        required_inputs=("primary_objective", "supplied_examples"),
        required_capabilities=(),
        prerequisites=("Relevant examples explicitly supplied in PIR context/inputs",),
        incompatible_with=(),
        incompatible_conditions=("no_supplied_examples_available",),
        dependencies=(),
        estimated_calls_min=0,
        estimated_calls_max=0,
        estimated_token_overhead_min=200,
        estimated_token_overhead_max=1200,
        known_limitations=(
            "Cannot operate without supplied examples; must not fabricate an example store.",
            "Increases prompt token usage proportional to example length.",
        ),
        research_references=(
            "Brown et al. (2020), Language Models are Few-Shot Learners",
        ),
    ),
    TechniqueDefinition(
        id=TechniqueId.CONTRASTIVE_PROMPTING,
        version="1.0",
        name="Contrastive Prompting",
        execution_kind=ExecutionKind.SINGLE_PROMPT_TRANSFORMATION,
        methodology_description=(
            "Pairs acceptable and unacceptable output patterns or boundary rules "
            "directly in the prompt when strict negative constraints, format "
            "distinctions, or common failure boundaries must be enforced."
        ),
        applicable_characteristics=(
            "explicit_negative_constraints",
            "strict_format_or_boundary_distinctions",
        ),
        required_inputs=("primary_objective",),
        required_capabilities=(),
        prerequisites=("Meaningful distinction between valid and invalid outputs",),
        incompatible_with=(),
        incompatible_conditions=("no_meaningful_valid_vs_invalid_boundary",),
        dependencies=(),
        estimated_calls_min=0,
        estimated_calls_max=0,
        estimated_token_overhead_min=150,
        estimated_token_overhead_max=500,
        known_limitations=(
            "Unnecessary when outputs are unconstrained or purely open-ended.",
            "Poorly chosen negative examples can confuse weak models.",
        ),
        research_references=(
            "Chia et al. (2023), Contrastive Chain-of-Thought Prompting",
        ),
    ),
    TechniqueDefinition(
        id=TechniqueId.LEAST_TO_MOST,
        version="1.0",
        name="Least-to-Most Prompting",
        execution_kind=ExecutionKind.MULTI_STAGE_METHODOLOGY,
        methodology_description=(
            "Decomposes a problem into ordered subproblems (1 call), validates the "
            "dependency DAG, solves each subproblem sequentially with dependency "
            "outputs (1..4 calls), and synthesizes the final answer (1 call)."
        ),
        applicable_characteristics=(
            "decomposable_task",
            "sequential_subproblem_dependencies",
            "reasoning_or_multi_step_pipeline",
        ),
        required_inputs=("primary_objective",),
        required_capabilities=(),
        prerequisites=(
            "Task is decomposable into dependent subproblems",
            "Sufficient multi-call execution budget (3..6 calls)",
        ),
        incompatible_with=(
            TechniqueId.DIRECT_PROMPTING,
            TechniqueId.PLAN_AND_SOLVE,
        ),
        incompatible_conditions=(
            "non_decomposable_single_step_task",
            "no_sequential_subproblem_dependencies",
        ),
        dependencies=(),
        estimated_calls_min=3,
        estimated_calls_max=6,
        estimated_token_overhead_min=900,
        estimated_token_overhead_max=3600,
        known_limitations=(
            "Higher latency and call cost across sequential subproblem calls.",
            "Errors in early sub-steps propagate to dependent downstream steps.",
        ),
        research_references=(
            "Zhou et al. (2022), Least-to-Most Prompting Enables Complex Reasoning in Large Language Models",
        ),
    ),
    TechniqueDefinition(
        id=TechniqueId.PLAN_AND_SOLVE,
        version="1.0",
        name="Plan-and-Solve Prompting",
        execution_kind=ExecutionKind.MULTI_STAGE_METHODOLOGY,
        methodology_description=(
            "Adapted two-call Plan-and-Solve: formulates a structured JSON execution "
            "plan (variables, ordered steps, constraint checks), validates it against "
            "PIR mandatory constraints, and executes the plan in a second call."
        ),
        applicable_characteristics=(
            "decomposable_task",
            "reasoning_or_engineering_planning",
            "complex_multi_constraint_execution",
        ),
        required_inputs=("primary_objective",),
        required_capabilities=(),
        prerequisites=("Decomposable reasoning or multi-step execution task",),
        incompatible_with=(
            TechniqueId.DIRECT_PROMPTING,
            TechniqueId.LEAST_TO_MOST,
        ),
        incompatible_conditions=("trivial_single_step_task",),
        dependencies=(),
        estimated_calls_min=2,
        estimated_calls_max=2,
        estimated_token_overhead_min=600,
        estimated_token_overhead_max=1800,
        known_limitations=(
            "Redundant if combined with Least-to-Most decomposition.",
            "Planning overhead is unwarranted for simple direct prompts.",
        ),
        research_references=(
            "Wang et al. (2023), Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models",
        ),
    ),
    TechniqueDefinition(
        id=TechniqueId.SELF_CONSISTENCY,
        version="1.0",
        name="Self-Consistency",
        execution_kind=ExecutionKind.MULTI_STAGE_METHODOLOGY,
        methodology_description=(
            "Samples multiple independent reasoning paths and selects the most "
            "consistent answer across candidates when answers are objectively "
            "comparable."
        ),
        applicable_characteristics=(
            "reasoning_required",
            "objectively_comparable_answers",
        ),
        required_inputs=("primary_objective",),
        required_capabilities=(),
        prerequisites=(
            "Objectively comparable candidate answers",
            "Candidate generation budget >= 3",
        ),
        incompatible_with=(TechniqueId.DIRECT_PROMPTING,),
        incompatible_conditions=(
            "open_ended_creative_task",
            "non_comparable_outputs",
            "insufficient_candidate_budget",
        ),
        dependencies=(),
        estimated_calls_min=3,
        estimated_calls_max=6,
        estimated_token_overhead_min=1200,
        estimated_token_overhead_max=4500,
        known_limitations=(
            "Multiplies generation cost by candidate count.",
            "Meaningless for open-ended creative tasks without canonical answer consensus.",
        ),
        research_references=(
            "Wang et al. (2022), Self-Consistency Improves Chain of Thought Reasoning in Language Models",
        ),
    ),
    TechniqueDefinition(
        id=TechniqueId.CHAIN_OF_VERIFICATION,
        version="1.0",
        name="Chain-of-Verification",
        execution_kind=ExecutionKind.MULTI_STAGE_METHODOLOGY,
        methodology_description=(
            "Generates an initial draft (1 call), plans verification questions "
            "(1 call), answers each question independently in factored mode "
            "(1..4 calls), and produces a revised answer with claim report (1 call)."
        ),
        applicable_characteristics=(
            "verifiable_claims_or_constraints",
            "evidence_or_accuracy_critical",
        ),
        required_inputs=("primary_objective",),
        required_capabilities=(),
        prerequisites=(
            "Verifiable claims or explicit verification criteria",
            "External retrieval capability when external evidence verification is required",
        ),
        incompatible_with=(TechniqueId.DIRECT_PROMPTING,),
        incompatible_conditions=(
            "no_verifiable_claims_or_criteria",
            "external_verification_required_without_retrieval_capability",
        ),
        dependencies=(),
        estimated_calls_min=4,
        estimated_calls_max=7,
        estimated_token_overhead_min=1400,
        estimated_token_overhead_max=4500,
        known_limitations=(
            "Internal checking alone cannot validate live external facts without retrieval.",
            "Adds verification latency and token overhead.",
        ),
        research_references=(
            "Dhuliawala et al. (2023), Chain-of-Verification Reduces Hallucination in Large Language Models",
        ),
    ),
    TechniqueDefinition(
        id=TechniqueId.SELF_REFINE,
        version="1.0",
        name="Self-Refine",
        execution_kind=ExecutionKind.MULTI_STAGE_METHODOLOGY,
        methodology_description=(
            "Produces an initial output (1 call), then loops through separate "
            "typed feedback (1 call) and refinement (1 call) stages up to "
            "max_refinement_iterations until no actionable issues remain or "
            "no-change/budget stopping triggers."
        ),
        applicable_characteristics=(
            "actionable_quality_or_constraint_criteria",
            "iterative_polish_beneficial",
        ),
        required_inputs=("primary_objective",),
        required_capabilities=(),
        prerequisites=(
            "Actionable feedback criteria",
            "Refinement iteration budget >= 1",
        ),
        incompatible_with=(TechniqueId.DIRECT_PROMPTING,),
        incompatible_conditions=(
            "no_actionable_feedback_criteria",
            "zero_refinement_iteration_budget",
        ),
        dependencies=(),
        estimated_calls_min=2,
        estimated_calls_max=5,
        estimated_token_overhead_min=800,
        estimated_token_overhead_max=3600,
        known_limitations=(
            "Self-critique can miss blind spots shared with initial generation.",
            "Bounded iterations increase total calls and latency.",
        ),
        research_references=(
            "Madaan et al. (2023), Self-Refine: Iterative Refinement with Self-Feedback",
        ),
    ),
)


def default_registry() -> TechniqueRegistry:
    """Return the validated Milestone 2 technique registry with all 9 methodologies."""
    return TechniqueRegistry(DEFAULT_TECHNIQUES)
