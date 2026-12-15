# Technique Composition and Optimization Rules

The compiler avoids naively running each selected technique end-to-end. Instead, it fuses prompt setup steps, selects a single primary generation backbone, shares candidate drafts across verification and refinement stages, and enforces safety ordering invariants.

## 1. Prompt Transformations (Inlined Into Shared `construct_prompt`)

- **Dynamic Few-Shot** (`example_selection`): Deterministically ranks user-supplied and curated examples using lexical similarity (`0` LLM calls) and passes `selected_examples` into `construct_prompt`. Eliminates a separate answer-generation call.
- **Contrastive Prompting** (`contrastive_pair_selection`): Selects/constructs positive vs. unacceptable contrast pairs (`0` LLM calls) and injects `contrastive_pairs` into `construct_prompt`. Eliminates a separate generation call.
- **Meta-Prompting** (`meta_prompt_generation`): Generates validated task-specific scaffolding once (`1` LLM call), verifies that mandatory constraints remain intact and injection overrides are absent, and feeds `validated_meta_guidance` into `construct_prompt`. Aborts (`VALIDATION_FAILED`) or falls back only if explicitly configured when mandatory constraints are dropped.

## 2. Primary Generation Backbone (Mutually Exclusive Selection)

Only one primary backbone is instantiated per plan:
1. **Least-to-Most** (`decomposition` -> `subproblem_execution` -> synthesis or candidates). Incompatible with `Plan-and-Solve`.
2. **Plan-and-Solve** (`plan_generation` -> `primary_generation` or candidates). Incompatible with `Least-to-Most`.
3. **Self-Consistency** (`candidate_generation` -> `candidate_aggregation`), when selected without `Least-to-Most` or `Plan-and-Solve`.
4. **Direct Prompting / Baseline Draft** (`primary_generation`), when none of the above is selected.

## 3. Self-Consistency Composition & Independence Disclosure

- Standalone `Self-Consistency` runs `N >= 3` isolated candidate calls using identical `compiled_prompt_bundle` inputs (no cross-candidate visibility) with configured `temperature` / `top_p`.
- When composed with `Plan-and-Solve`, `Least-to-Most`, or `Meta-Prompting`:
  - Candidate calls execute in isolation from each other, sharing the upstream validated plan, subproblem solutions, or meta-guidance.
  - Because upstream planning is shared, `compile_strategy()` appends an explicit warning to `compilation_warnings` and `optimization_report.semantic_limitations` disclosing that candidates are not fully independent end-to-end reasoning paths.
- `Self-Consistency` + creative open-ended tasks remains excluded by router applicability rules unless consensus has an objective interpretation.

## 4. Verification and Refinement Ordering

- Both `Self-Refine` and `Chain-of-Verification` reuse the upstream draft artifact (`draft_answer`) rather than generating a redundant initial draft.
- When both `Self-Refine` and `Chain-of-Verification` are selected:
  - The compiler orders `Self-Refine` (`refine_feedback` -> `refine_apply`) **before** `Chain-of-Verification` (`verify_questions` -> `verify_answers` -> `verify_revise`).
  - Rationale: Refining *after* verification can modify factual claims and silently invalidate earlier verification verdicts.
  - As a defense-in-depth runtime invariant, `execute_compiled_plan()` tracks `verified_text_snapshot`; if any plan ever mutates the text via `REFINEMENT` after `VERIFICATION_REVISION`, status downgrades to `COMPLETED_WITH_LIMITATIONS` with an explicit verification-invalidation warning.
- Mandatory verification (`is_mandatory=True`) is never dropped to fit an insufficient budget.

## 5. Optimization Accounting (`OptimizationReport`)

- `before_estimated_calls` sums standalone technique costs (including separate generation calls for prompt transforms and separate initial drafts for `Chain-of-Verification` / `Self-Refine`).
- `after_estimated_calls` sums only the compiled stages' call bounds (plus Milestone 1 analysis when `include_analysis_in_budget=True`), recording eliminated operations such as `separate_few_shot_generation_call`, `separate_contrastive_generation_call`, `cove_duplicate_initial_draft_call`, and `self_refine_duplicate_initial_draft_call`.
