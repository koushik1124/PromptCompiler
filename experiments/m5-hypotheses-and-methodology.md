# Milestone 5 Experimental Hypotheses and Methodology

## Pre-Registered Hypotheses (Not Established Findings)

- **H1**: Adaptive prompting improves compliance with explicit constraints on complex tasks.
- **H2**: Decomposition and Self-Consistency can improve objectively measurable reasoning correctness.
- **H3**: Verification and refinement can identify and correct specific output errors.
- **H4**: Direct prompting remains competitive on simple, well-defined tasks.
- **H5**: Advanced prompting introduces additional token and latency costs that may not always justify its use.

## Evaluation Modes & Fairness Design

| Mode | Pipeline | Model & Options | Call Structure |
| --- | --- | --- | --- |
| **B0 — Raw Direct** | Raw instruction + same supplied context -> 1 generation call (no PIR analysis, no advanced techniques) | `qwen/qwen3.8-27b`, `temperature=0.0`, `max_output_tokens=600`, `response_format="text"` | 1 call |
| **B1 — Structured Direct** | Milestone 1 PIR analysis -> clarification gate -> Protected Constraint Envelope -> 1 direct generation call | Analysis: `json_object`; Direct generation: `temperature=0.0`, `max_output_tokens=600`, `response_format="text"` | Up to 2 calls |
| **P1 — PromptCompiler** | Milestone 1 PIR analysis -> Milestone 2 routing -> Milestone 4 DAG compilation -> sequential bounded runtime -> deterministic final validation | Analysis & internal schemas: `json_object`; Final output: task-matched (`text` for prose, `json_object` for JSON specs); `disable_parallel_stages=True` | Bounded (`<= 9` calls/case in pilot) |

### Sampling Parameter Disclosure
- `temperature=0.0` is held constant across `B0`, `B1`, and deterministic/planning stages of `P1`.
- Notice that non-zero temperature (`sc_temperature`) is intentionally documented for multi-candidate `Self-Consistency` diversity when enabled; `retries=0` is uniform across all runs.

## Pilot Rate-Limit Precautions (`qwen/qwen3.8-27b`)
- Sequential execution only (`disable_parallel_stages=True`).
- Minimum `10.0s` pacing enforced between **every** provider HTTP attempt across all modes and internal stages.
- Zero automatic retries (`retries=0`).
- Global attempt cap `25` across all `3` cases x `3` modes (`9` runs total).
- Cumulative post-call token threshold `40,000` and wall-clock limit `1,200.0s`.
- Immediate early termination after `2` consecutive `RateLimitError` failures; `Retry-After` headers respected when waiting.
- Live requests remain strictly disabled until explicit `--approve-live` execution.

## Metrics & Denominators
- **End-to-End Success Rate**: `completed_runs / attempted_runs` (excludes runs halted by provider, rate-limit, or budget failures from quality denominators while reporting failure counts separately).
- **Conditional Objective Correctness Rate**: fraction of completed applicable runs passing deterministic exact/numeric/field checks.
- **Conditional Constraint Adherence Rate**: fraction of completed applicable runs passing all deterministic formatting, word limit, exclusion, and key checks.
- **Clarification Behavior**: accuracy on expected ambiguous/contradictory cases plus count of unnecessary clarifications.
- **Efficiency**: logical calls, actual HTTP attempts, prompt/completion/total reported tokens (`calls_missing_usage` counted explicitly), and latency.
- **Blind Human Evaluation**: randomized, seeded `A/B/C` comparison sheets (`blind_review.json`) separated from mode keys (`blind_mapping.json`), initialized cleanly as `pending`.
