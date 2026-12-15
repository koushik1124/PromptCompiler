# Advanced Prompting Engine (`src/promptcompiler/engine/`)

Milestone 3 implements all nine registered prompting techniques as individually executable Python modules inside a shared, bounded `ExecutionContext`.

> **Scope boundary:** Milestone 3 executes **individual techniques** inside `promptcompiler.engine`. Multi-technique strategy compilation (`StrategyPlan` -> compiled multi-technique pipeline) and an end-to-end public execution REST API remain Milestone 4.

## Architecture

```text
TechniqueInput (PIR + context + supplied_examples + TechniqueConfig)
       │
       ▼
execute_technique(technique_id, tech_input, ctx)
       │
       ├── Single-Prompt Techniques:
       │     direct_prompting | dynamic_few_shot | contrastive_prompting
       │
       └── Multi-Stage Methodologies:
             meta_prompting | least_to_most | plan_and_solve |
             self_consistency | chain_of_verification | self_refine
       │
       ▼ (every model request passes through ExecutionContext.call())
ExecutionContext (atomic slot reservation, retry clamping, deadline, cancellation, usage accounting)
       │
       ▼
TechniqueResult (status, final_output, stages, artifacts, validation, budget, events)
```

## Security and Constraint Preservation Invariants

1. **Protected Constraint Envelope (`build_constraint_envelope`)**: Every system message includes an immutable `[PROTECTED CONSTRAINT ENVELOPE]` listing the primary objective, mandatory constraints, output requirements, verification requirements, and optional preferences. System instructions explicitly forbid overriding this envelope.
2. **Untrusted Data Framing (`wrap_untrusted`)**: User instructions, supplied context, retrieved/curated examples, generated meta-prompts, subproblem solutions, initial drafts, verification answers, and critique feedback are JSON-encoded (`<`/`>` escaped as `\u003c`/`\u003e`) inside `<untrusted_data label="...">...</untrusted_data>`.
3. **Structured Intermediate Contracts**: Machine-consumed intermediate outputs (`MetaPromptArtifact`, `DecompositionPlan`, `SubproblemSolution`, `ExecutionPlanArtifact`, `CandidateAnswer`, `VerificationPlan`, `VerificationAnswer`, `VerificationRevision`, `RefinementFeedback`) are validated with strict Pydantic schemas (`extra="forbid"`). Structured output enforces syntactic shape only and never guarantees semantic correctness.

## Related Documentation

- [Technique Implementations](technique-implementations.md)
- [Execution Context](execution-context.md)
- [Prompt Template Specification](prompt-template-specification.md)
- [Technique Registry](technique-registry.md)
