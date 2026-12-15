# Bounded Execution Context (`src/promptcompiler/engine/context.py`)

`ExecutionContext` mediates **every** provider request during Milestone 3 technique execution, enforcing hard request limits, concurrency safety, timeouts, deadlines, cancellation, and explicit usage accounting.

## Enforced Controls (`ExecutionBudget`)

| Control | Mechanism | Guarantee Type |
| --- | --- | --- |
| `max_provider_attempts` | Atomic lock-protected reservation of `1 + effective_retries` slots *before* calling `provider.complete()`, releasing unused retry slots upon return. | **Hard cap** (including concurrent `asyncio.gather` calls and `GroqProvider` internal retries). |
| `max_estimated_input_tokens` | Character-based pre-call estimate (`(len + 3) // 4`) checked under lock prior to reserving a call. | **Pre-call estimate guard** (not model-tokenizer exact). |
| `max_cumulative_tokens` | Checked before issuing each subsequent call against cumulative reported `total_tokens`. | **Post-call cumulative threshold** (not a pre-call hard cutoff on completion length). |
| `max_output_tokens_per_call` | Passed as advisory/budget configuration; `Provider.complete` remains model-independent. | **Advisory** unless provider enforces output limits. |
| `request_timeout_seconds` & `deadline_seconds` | `asyncio.timeout(min(request_timeout, remaining_deadline))` wraps each provider call. | **Hard local wall-clock timeout / deadline**. |
| Cancellation | `ctx.cancel(reason)` and `asyncio.CancelledError` handling prevent subsequent calls and record events. | **Immediate pre-call / async cancellation**. |
| `max_candidate_generations`, `max_refinement_iterations`, `max_subproblems`, `max_verification_questions` | Clamped deterministically inside each technique (`min(config_val, budget_val)`). | **Hard structural bounds**. |

## Missing Usage Accounting

`BudgetConsumption` distinguishes missing usage from zero usage:
- `calls_with_usage` and `calls_missing_usage` track exact response counts.
- When `calls_with_usage == 0` (e.g., provider failed or omitted `usage`), `reported_prompt_tokens`, `reported_completion_tokens`, and `reported_total_tokens` are explicitly `null` (`None`), **never** `0`.
- `token_bound_type` is fixed to `"post_call_cumulative_and_estimated_input"`.
