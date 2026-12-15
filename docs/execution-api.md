# Compilation and Execution API (`api.py`)

Milestone 4 preserves all Milestone 1/2 endpoints (`GET /health`, `POST /api/v1/analyze`, `GET /api/v1/techniques`, `POST /api/v1/route`) and adds compilation, synchronous execution, and Server-Sent Events (SSE) execution endpoints.

## `POST /api/v1/compile`

- **Auth / Provider Requirement**: Zero credentials required; issues zero LLM calls.
- **Request (`CompileRequest`)**: `pir` (validated PIR), optional `routing_config`, optional `generation_options`, optional `execution_budget`, `provider_name` (`"groq"` or `"fake"`), optional `model_id`.
- **Response (`CompileResponse`)**: `strategy_plan`, `compiled_plan`, `compilation_report`, `budget_estimates`, `capability_requirements`, `compilation_status`, `validation_errors`.

## `POST /api/v1/execute`

- **Request (`ExecuteRequest`)**: Raw `instruction` (`1..12000` chars), optional `context`, optional `supplied_examples`, `routing_config`, `execution_budget`, optional `generation_options`, optional `model_id`. Unknown fields (`extra="forbid"`) are rejected with HTTP `422`.
- **Pipeline**: Runs Milestone 1 analysis -> Milestone 2 routing -> Milestone 4 compilation & validation -> Milestone 4 DAG execution -> deterministic output validation under one shared `ExecutionContext`.
- **Response (`ExecuteResponse`)**: `pir`, `strategy_plan`, `compiled_plan`, `final_output`, `execution_status`, `validation_report`, `usage`, `trace`, `limitations`, `questions`, `failure_reason`, `simulated`.

## `POST /api/v1/execute/stream` (SSE)

Streams `StreamProgressEvent` frames (`id:`, `event:`, `data:`) in execution order:
1. `analysis_started` / `analysis_completed` / `budget_updated`
2. `strategy_selected`
3. `compilation_completed`
4. Per-stage events: `stage_started`, `candidate_completed`, `refinement_completed`, `verification_completed`, `stage_completed`, `stage_failed`, `budget_updated`
5. Terminal summary: `execution_completed` or `execution_failed`, followed by `result`

### Stream Safety & Disconnect Handling

- Polls `request.is_disconnected()` and cancels both the shared `ExecutionContext` (`ctx.cancel(...)`) and the background asyncio execution task upon client disconnect.
- Never streams credentials, authorization headers, hidden reasoning traces, or private system prompt envelopes.
