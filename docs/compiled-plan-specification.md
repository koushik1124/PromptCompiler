# CompiledPlan Specification (`1.0`)

`CompiledPlan` is the versioned execution IR produced by `compile_strategy()` (`compiler_version = "prompt-compiler-v1"`). No arbitrary executable code is serialized into the plan; stages are represented declaratively using typed `OperationType` enums.

## Schema Fields

| Field | Type | Purpose |
| --- | --- | --- |
| `plan_id` | `str` | Deterministic SHA-256 content hash (`plan-<16hex>`) over PIR ref, techniques, options, budget, provider, and model. |
| `schema_version` | `"1.0"` | Compiled plan contract version. |
| `compiler_version` | `"prompt-compiler-v1"` | Compiler version identifier. |
| `pir_reference` | `dict[str, str]` | SHA-256 hash and metadata linking back to the originating PIR. |
| `strategy_plan_reference` | `dict[str, str]` | Originating router version and status. |
| `compilation_status` | `CompilationStatus` | `COMPILED`, `CLARIFICATION_REQUIRED`, `INFEASIBLE`, or `REJECTED`. |
| `selected_techniques` | `tuple[TechniqueId, ...]` | Technique IDs composed into this plan. |
| `stages` | `tuple[CompiledStage, ...]` | Ordered DAG stages to execute. |
| `stage_dependencies` | `dict[str, tuple[str, ...]]` | Explicit stage-to-upstream-stages adjacency map. |
| `model_profile` | `ModelCapabilityProfile` | Resolved provider/model capability profile. |
| `generation_options` | `GenerationOptions` | Model, temperature, top-p, max output tokens, response format, timeout, retries. |
| `required_capabilities` | `tuple[str, ...]` | Capabilities requested by the task/router. |
| `runtime_capabilities_available` | `tuple[str, ...]` | Actual Milestone 4 runtime capabilities (`RUNTIME_CAPABILITIES`). |
| `mandatory_constraints` | `tuple[str, ...]` | Extracted mandatory constraints carried in protected envelopes. |
| `execution_bounds` | `ExecutionBudget` | Unified call, candidate, subproblem, verification, refinement, token, and deadline caps. |
| `analysis_included_in_budget` | `bool` | Whether the Milestone 1 analysis call is included in reported estimates. |
| `estimated_model_calls` | `tuple[int, int]` | `[min_calls, max_calls]` accounting for shared stages and dynamic upper bounds. |
| `estimated_tokens` | `tuple[int, int]` | `[min_tokens, max_tokens]` heuristic planning estimate. |
| `optimization_report` | `OptimizationReport` | Before/after comparison of standalone vs. compiled calls and eliminated operations. |
| `compilation_warnings` | `tuple[str, ...]` | Explicit semantic caveats (e.g., unknown model profile or shared-plan candidate dependence). |
| `unsupported_operations` | `tuple[str, ...]` | Explicit unsupported capability/option identifiers when rejected. |
| `infeasibility_reasons` | `tuple[str, ...]` | Reasons preventing compilation or execution. |

## Supported `OperationType` Values

- Prompt setup (`0` calls except `META_PROMPT_GENERATION`): `example_selection`, `contrastive_pair_selection`, `meta_prompt_generation`, `prompt_construction`
- Backbone generation: `plan_generation`, `decomposition`, `subproblem_execution`, `primary_generation`, `candidate_generation`, `candidate_aggregation`
- Post-generation verification & refinement: `verification_question_generation`, `verification_answering`, `verification_revision`, `feedback_generation`, `refinement`
- Final deterministic validation (`0` calls): `output_validation`

## Static vs. Dynamic Stage Expansion

Each `CompiledStage` includes `DynamicExpansionSpec(is_dynamic, max_expansions, expansion_source)`:
- Static stages (`is_dynamic=False`): single deterministic invocation.
- Bounded dynamic stages (`is_dynamic=True`): runtime expands subproblems (`subproblems` <= `execution_bounds.max_subproblems`), candidates (`candidate_count` <= `execution_bounds.max_candidate_generations`), factored verification questions (`verification_questions` <= `execution_bounds.max_verification_questions`), or refinement feedback/edits (`refinement_iterations` <= `execution_bounds.max_refinement_iterations`).
