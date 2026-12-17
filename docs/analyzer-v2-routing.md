# Analyzer-v2 routing investigation

**The captured PIR validates. The current router rejects the plan before generation.** Five attempts include analysis, leaving four for the rest of the pipeline. Even the lower estimate for the retained stages is six additional calls.

## Evidence and method

The [sanitized fixture](../tests/fixtures/pir_evidence_v2.json) retains the original completion, validated PIR, prompt hashes and selected provider metadata. The prior live diagnostic used qwen/qwen3.8-27b, finished with `stop` after one attempt, and reported 1,878 prompt and 1,667 completion tokens (3,545 total), with zero validation errors. The full system and template hashes match the current analyzer-v2 messages.

For the [offline replay](analyzer-v2-routing-replay.json), a fake provider returned the captured completion and usage to `run_p1_compiled` with the [recovery configuration](../experiments/configs/m5_recovery_diagnostic_v1.json). The parsed PIR equalled the saved validated PIR. The replay observed the inputs and returns of `_build_stages` before the router discarded infeasible candidates. No model requests or downstream generation occurred. The JSON preserves the full feature record, all nine applicability decisions, exact rationales, estimates, compiler rejection, sensitivity checks and output validator probes. The [integration tests](../tests/test_analyzer_integration.py) reproduce the default prompt, validated PIR and budget rejection.

## Why the router stopped

The PIR describes one simple analysis objective with provided input and structured output. The feature extractor found no reasoning requirement, creativity, external knowledge, external verification, evidence requirement, blocking ambiguity or missing mandatory input. It did detect mandatory internal verification and inferred sequential dependencies.

| Technique | Applicability and disposition |
| --- | --- |
| Direct prompting | Excluded by decomposability and mandatory verification. |
| Meta-prompting | Applicable and selected on constraint count, then pruned as optional. |
| Dynamic few-shot | Blocked because the PIR supplied no demonstrations. |
| Contrastive prompting | Applicable for strict structured output. Shared with generation at zero extra calls. |
| Least-to-Most | Applicable and preferred because features indicated sequential dependencies. The pruning list never removes this backbone. |
| Plan-and-Solve | Applicable for decomposable analysis with sequencing. Excluded to avoid duplicating Least-to-Most. |
| Self-consistency | Answers were comparable, but the reasoning requirement was absent. The generic exclusion message overstates the missing features. |
| Chain-of-Verification | Selected for internal checking. It is the only technique explicitly marked mandatory here. |
| Self-refinement | Applicable to actionable constraints. Skipped on a noncreative task with verification selected. |

| Candidate stage | Calls | Estimated tokens |
| --- | ---: | ---: |
| Analysis baseline | 1 | 900–2,200 |
| Meta-prompting, pruned | 1 | 450–1,300 |
| Least-to-Most including contrastive prompting | 3–6 | 1,050–4,100 |
| Verification and revision using the existing draft | 3–6 | 1,000–3,400 |
| Initial candidate | 8–14 | 3,400–11,000 |
| After pruning | **7–13** | **2,950–9,700** |

[Router totals](../src/promptcompiler/routing/router.py#L327) compare upper bounds against five calls, 16,000 estimated tokens and six stages. Only the call ceiling fails. The experiment's 12,000 cumulative token threshold is separate. Analysis alone used more than the static baseline maximum, so these estimates cannot establish actual end-to-end token cost. The compiler [propagates infeasibility](../src/promptcompiler/compiler/compiler.py#L174) with zero stages. No technique was executed or returned as a final selection.

## Causal checks

- [Feature extraction](../src/promptcompiler/routing/features.py#L135) combines explicit constraints and explicit output requirements. Three identical pairs count as six. At four entries the count independently supports decomposition. The complexity label stays simple.
- [Sequential dependency detection](../src/promptcompiler/routing/features.py#L185) treats two or more instructions as ordered. Here five entries describe the extraction, format, type, fence restriction and source. No intermediate result feeds a later calculation. The same count triggers [decomposability](../src/promptcompiler/routing/features.py#L222). There is no direct rule counting JSON fields or success criteria as subproblems.
- [Verification extraction](../src/promptcompiler/routing/features.py#L475) marks any mandatory verification requirement as mandatory regardless of provenance. The three inferred checks concern syntax, numeric type and fences. [Applicability](../src/promptcompiler/routing/applicability.py#L498) selects internal model checking without testing local validator coverage. [Selection and pruning](../src/promptcompiler/routing/router.py#L521) protect this technique and retain the decomposition backbone.
- In revalidated, in-memory probes, omitting the seven success criteria or just the duplicate output list left the estimate at 7–13 calls. Retaining only the first instruction yielded 6–9. Combining that change with omitting the duplicate list cleared both sequencing and decomposition but still required 5–8. Omitting only verification yielded 4–7. All exceeded the five-call ceiling at the upper bound. These probes isolate triggers and are not proposed edits to the PIR.

## Runtime output checks

[validate_final_output](../src/promptcompiler/compiler/output_validator.py#L84) rejected malformed JSON, fenced JSON wrappers and missing snake_case keys. It accepted quoted and Boolean amounts, NaN, an extra key, embedded triple backticks and a factually wrong number. Key detection uses a regex over the instruction. It cannot guarantee an exact shape or recognize arbitrary key names.

The [offline benchmark evaluator](../src/promptcompiler/experiments/m5_metrics.py#L164) checks prohibited literals and reference values separately. Its case-specific rules caught the embedded fence and wrong amount but accepted a quoted amount. Its numeric-value helper can reject strings and Booleans when configured. Benchmark answers must never become runtime verification inputs. The captured PIR contains inferred expected values from the same analyzer, which are not independent evidence of factual accuracy.

## Proposed correction for review

1. Count exact duplicates once for feature scoring while preserving all original entries, strengths and provenance. Require evidence of dependent actions or distinct subgoals before treating instruction fragments as sequential work. Keep genuine multi-step decomposition available.
2. Separate the need to verify from the method used. Add deterministic coverage for unambiguous field types, finite numbers excluding Booleans, and explicit fence bans. Assign only checks with proven coverage to local validation. Retain mandatory unresolved, semantic, factual and external verification obligations. Avoid using benchmark labels or hardcoded field names.
3. When an unblocked simple structured task has no actual dependency or reasoning requirement and every mandatory check is locally covered, allow direct generation with optional zero-call transforms and final validation. This would cost two calls including analysis, subject to successful generation. Source accuracy remains a separate obligation wherever required.

No routing, compiler eligibility, output validation, prompt text or budget changes were made in this investigation.
