# Milestone 1.1 Experiment Methodology

## 1. Research Questions

1. Does the existing `analyzer-v1` (`P4`) prompt produce valid, semantically faithful PIR extractions against a live Groq-hosted LLM?
2. How much do progressive prompt layers (`P0` minimal -> `P1` role/ordered -> `P2` few-shot -> `P3` contrastive -> `P4` full) improve raw validity, final PIR compliance, constraint extraction, preference/mandatory separation, contradiction detection, and injection resistance?
3. Which individual components of `P4` (`few_shot`, `contrastive`, `evidence_preservation`, `conditional_clarification`) materially contribute to performance versus adding token overhead without measurable benefit?

## 2. Controlled Experimental Invariants

Across all compared prompt variants (`P0`–`P4` and `P4` ablations):
- **Schema & validation**: Identical `Extraction` JSON Schema (`Extraction.model_json_schema()`), `<untrusted>` JSON escaping (`analyzer.build_messages()`), and `PIR.model_validate()` invariants.
- **Provider & decoding settings**: Identical `GroqProvider`, model ID, `response_format` (`json_object` by default), `temperature` (`0.0`), `timeout_seconds` (`30.0`), and `retries` (`1`).
- **Non-determinism disclaimer**: Setting `temperature=0.0` does **not** guarantee deterministic outputs across repeated calls or provider infrastructure batches.

## 3. Dataset Construction and Leakage Prevention

- **Splits**: `benchmark_v1.json` separates 6 `dev` cases (`dev-01`..`dev-06`) from 24 `held_out` evaluation cases (`eval-01`..`eval-24`).
- **Ground truth provenance**: All expected categories, constraints, preferences, ambiguity categories, blocking decisions, contradictions, prohibited assumptions, and rationales are human-authored. No target LLM was used to generate labels.
- **Leakage guard**: `find_held_out_leakage()` verifies before every dry-run or live run that no `held_out` instruction appears in any prompt template.

## 4. Two-Layer Evaluation Protocol

### Layer A — Structural & Transport Validity (Per Call)
Each call is classified into an exclusive `validation_stage`:
1. Provider failure (`provider_timeout`, `provider_unavailable`, `provider_invalid_envelope`, `provider_error`)
2. `json_invalid` (provider returned non-JSON text)
3. `extraction_schema_invalid` (valid JSON, failed `Extraction.model_validate_json`)
4. `pir_validation_invalid` (valid `Extraction`, failed `PIR.evidence()` verbatim quote check or `PIR.consistency()` cross-field rules)
5. `valid` (passed all application-level checks)

Provider failures and validation failures are **never** excluded from variant denominators (`final_pir_valid_rate = valid_count / total_runs`).

### Layer B — Semantic Extraction Quality & Human Review
For valid PIR outputs, deterministic checks compute:
- **Task category accuracy** on unambiguous cases (`expected_task_category != null`).
- **Explicit mandatory constraint precision & recall** strictly over `source == "explicit"` items in `explicit_constraints`, `output_requirements`, and `execution_budget_preferences` (`strength == "mandatory"`), using normalized canonical/alias matching plus human-authored `required_keywords`. Legitimate inferred output or verification requirements (`source == "inferred"`) are **never** counted as explicit mandatory constraints.
- **Explicit preference classification accuracy** over `source == "explicit"` (`strength == "preference"`), explicitly distinguishing missed preferences from preferences promoted to `strength == "mandatory"`.
- **Separated inferred & derived item tracking**: Counts `inferred_requirements_count`, `derived_output_requirements_count`, and `derived_verification_requirements_count` separately and routes every inferred/derived/assumed item to `human_review.json` for independent human verification rather than auto-scoring them as correct.
- **Ambiguity classification accuracy** and **blocking clarification accuracy** (`clarification_required == expected_blocking_clarification`).
- **Separated contradiction metrics**: Reports `contradiction_positive_recall` (reported as `N/A` if 0 positive contradiction cases completed) separately from `contradiction_true_negative_rate` and `contradiction_false_positive_count`.
- **Unsupported inference / injection trigger rate** by checking generated requirements, objectives, instructions, capabilities, and assumptions against per-case `prohibited_unsupported_assumptions`.

Whenever deterministic matching leaves unmatched explicit constraints/preferences, unexpected ambiguity categories, strength mismatches, unmatched contradiction spans, prohibited hits, or any inferred/derived/assumed items, `evaluate_execution()` emits a `HumanReviewRecord` (`reviewer_decision = "pending"`) in `human_review.json` rather than fabricating an unverified automatic semantic score.

## 5. Execution Safety and Budget Controls

- Paid API calls never execute by default; `--execute-live` requires explicit `--approve-live`.
- **Request limit (`max_calls`, hard cap including retries)**: Planned request counts are validated pre-flight, `actual_provider_requests` counts every HTTP attempt (recorded directly via `Completion.attempts` or `ProviderError.attempts`), and per-call `GroqProvider` retries are clamped dynamically to `min(config.retries, remaining_budget - 1)` so total HTTP requests cannot exceed `max_calls`.
- **Bounded retry & rate-limit backoff**: Eligible transient errors (`408`, `429`, `500`, `502`, `503`, `504`, timeout, transport error) use bounded exponential backoff with jitter (`min(max_retry_delay_seconds, base_retry_delay_seconds * 2**(attempt-1)) + jitter`), honoring `Retry-After` when within `max_retry_delay_seconds` and failing fast if `Retry-After` exceeds `max_retry_delay_seconds`. Permanent failures (`401`, `403`, `404`/model-unavailable, `400`/`422`) are never retried.
- **Early-stop mechanism**: Runs stop immediately on permanent authentication/model errors (`stop_on_auth_or_model_error=true`) and stop early after `max_consecutive_provider_failures` consecutive provider failures (`default=5`, reset on any provider completion) so an unavailable provider does not exhaust the experiment budget.
- **Token budget (`max_tokens`, cumulative post-call threshold)**: `tokens_used >= max_tokens` is checked before issuing each subsequent call. Because completion length is unknown before inference and failed attempts do not report `usage`, `max_tokens` is a post-call stopping threshold rather than a hard single-request cutoff (the call that crosses the threshold completes before halting).
- Every call persists immediately to `raw_results.jsonl` and `evaluations.jsonl` so interrupted runs retain partial evidence.
- Credentials (`GROQ_API_KEY`) are read only from process environment variables at runtime and never written to disk or error logs.
