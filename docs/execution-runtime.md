# Compiled Execution Runtime

`execute_compiled_plan()` (`src/promptcompiler/compiler/runtime.py`) validates and executes a `CompiledPlan` DAG asynchronously through one shared `ExecutionContext`.

## Pre-Execution Validation Gate

Every runtime invocation calls `validate_compiled_plan(plan, server_limits=server_limits)` before executing any provider request, verifying:
- `compilation_status == COMPILED`
- Stage count, `max_provider_attempts`, and `deadline_seconds` within `ServerSecurityLimits`
- Allowed model restriction (if configured) and `validate_options_against_profile()`
- Runtime capability consistency against `RUNTIME_CAPABILITIES`
- Template existence and version matching against `engine/templates.py`
- Dynamic expansion specs bounded by `execution_bounds`
- Topological DAG acyclicity and upstream artifact compatibility
- Minimum mandatory call count (`estimated_model_calls[0] <= execution_bounds.max_provider_attempts`)

Server-side `/api/v1/execute` always compiles plans server-side from validated PIR and `RoutingConfig` rather than accepting arbitrary client-supplied compiled plans.

## Unified Budget and Concurrency

- One `ExecutionContext(provider, execution_budget)` governs Milestone 1 `pir_analysis` AND all downstream compiled stages.
- Capacity (`max_provider_attempts` inclusive of retries, `max_estimated_input_tokens`) is reserved atomically under `asyncio.Lock` before each provider call.
- Cumulative reported token thresholds (`max_cumulative_tokens`) and per-call output caps (`max_output_tokens_per_call`) distinguish hard request reservations from post-call usage reporting. Missing provider `Usage` records increment `calls_missing_usage` explicitly rather than fabricating zeros.
- Bounded parallel execution (for independent `CANDIDATE_GENERATION` and factored `VERIFICATION_ANSWERING`) passes every call through `ctx.call()`.

## Runtime Capability Registry

Supported in Milestone 4 (`RUNTIME_CAPABILITIES`):
- `supplied_context_verification`
- `internal_model_checking`
- `deterministic_output_validation`

Unsupported in Milestone 4:
- Any mandatory live external retrieval capability (`external_retrieval_verification`, e.g., web search or live API lookup) is rejected explicitly (`INFEASIBLE` / `UNSUPPORTED_CAPABILITY`). Citations and external search results are never fabricated.

## Runtime Statuses (`RuntimeStatus`)

| Status | Meaning |
| --- | --- |
| `COMPLETED` | Validated plan finished all stages and deterministic output checks passed. |
| `COMPLETED_WITH_LIMITATIONS` | Output completed, but verification was invalidated by later refinement. |
| `CLARIFICATION_REQUIRED` | Blocking ambiguities, missing mandatory inputs, or contradictions halted execution. |
| `INFEASIBLE` | Mandatory constraints or budgets cannot be satisfied. |
| `VALIDATION_FAILED` | Intermediate constraint check or final deterministic output check failed. |
| `PROVIDER_FAILED` | Provider request error or invalid output could not be recovered. |
| `BUDGET_EXHAUSTED` | `max_provider_attempts`, estimated input limit, or cumulative threshold reached. |
| `DEADLINE_EXCEEDED` | Overall `deadline_seconds` elapsed. |
| `CANCELLED` | Explicit cancellation or client SSE disconnect aborted execution cleanly. |
| `UNSUPPORTED_CAPABILITY` | Mandatory external retrieval or unsupported model option rejected. |

## Deterministic Output Validation (`validate_final_output`)

Distinguishes deterministic checks (`passed`, `failed`, `not_applicable`) from semantic constraints (`not_verifiable_deterministically`):
- JSON syntax parsing, snake_case field presence from JSON specs, numeric word limits (`under N words`), line/bullet counts, prohibited literal exclusions, and Markdown table checks.
- Qualitative or semantic requirements (e.g. tone, coherence, ungrounded truthfulness) are explicitly reported in `unverifiable_semantically` rather than falsely claiming compliance.
