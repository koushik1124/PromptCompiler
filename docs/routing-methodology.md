# Routing Methodology (`src/promptcompiler/routing/`)

## 1. Feature Extraction (`features.py`)

`extract_features(pir, available_capabilities)` inspects the validated PIR deterministically without additional LLM calls and without fabricating numeric confidence scores.

- **Tri-state representation**: Boolean-like task traits use `FeatureAssessment(value="yes" | "no" | "unknown", source="explicit" | "inferred" | "mixed" | "none", evidence=(...))`. Unknown task categories or complexities remain `"unknown"` rather than silently defaulting to `"no"`.
- **Multi-signal rules (never category-only)**:
  - `sequential_dependencies`: `len(pir.instructions) >= 2` or explicit ordering markers (`first`, `then`, `finally`, etc.) in objectives.
  - `decomposability`: `task_complexity in {moderate, complex}`, `objective_count >= 2`, `len(pir.instructions) >= 2`, or `mandatory_constraint_count >= 4`.
  - `reasoning_requirements`: Analytical/math/debugging/comparison predicates or `moderate`/`complex` `software_engineering`/`analysis`/`research`.
  - `creativity_requirements`: `creative_video` or creative writing/storyboard/style cues.
  - `objective_answer_comparability`: `"no"` whenever `creativity_requirements == "yes"`; `"yes"` for deterministic calculations, coding/algorithmic logic, or structured classification/extraction.
  - `available_examples`: `"yes"` **only** when demonstration examples exist in `pir.available_context` or `provided` `input_requirements`.
- **Capability matching**: Matches `pir.required_external_capabilities` against `RoutingConfig.available_capabilities` using normalized exact/substring matching plus documented capability-family synonyms (`web_search`, `sec_filings`, `filesystem`, `repo_access`, `api_access`).

## 2. Applicability Rules (`applicability.py`)

Each of the 9 techniques has an independent rule returning `APPLICABLE`, `NOT_APPLICABLE`, `BLOCKED_PREREQUISITE`, or `EXCLUDED`:
- `dynamic_few_shot` -> `BLOCKED_PREREQUISITE` unless examples exist in the PIR.
- `self_consistency` -> `EXCLUDED` on creative or non-comparable tasks; `BLOCKED_PREREQUISITE` if `max_candidate_generations < 3` or `max_model_calls < 3`.
- `chain_of_verification` -> distinguishes `external_retrieval_verification` (requires retrieval capabilities; `BLOCKED_PREREQUISITE` if missing) from `internal_model_checking`.
- `least_to_most` -> requires both `decomposability == "yes"` and `sequential_dependencies == "yes"`.

## 3. Selection, Composition, and Budget Accounting (`router.py`)

1. **Clarification Gate**: Missing objective, blocking ambiguities, contradictions, or missing mandatory inputs immediately yield `CLARIFICATION_REQUIRED`.
2. **Mandatory Feasibility Gate**: Unmet mandatory capabilities or blocked mandatory external verification immediately yield `INFEASIBLE`.
3. **Composition & Mutual Exclusion**:
   - Prefer `direct_prompting` (+ zero-extra-call `dynamic_few_shot` / `contrastive_prompting` if applicable) on simple self-contained tasks.
   - Never combine `least_to_most` and `plan_and_solve` (redundant decomposition).
   - Never select `direct_prompting` alongside multi-stage methodologies.
4. **Shared-Stage Budget Planning**:
   - `include_analysis_in_budget=true` (default) accounts for `1` Milestone-1 analysis call (`900–2,200` tokens) inside `max_model_calls` and `max_estimated_tokens`.
   - `dynamic_few_shot` and `contrastive_prompting` share the primary generation stage (`0` extra calls).
   - `chain_of_verification` (`+1..2` calls) and `self_refine` (`+1..max_refinement_iterations` calls) share the preceding baseline draft instead of counting initial generation twice.
   - If total estimates exceed `execution_budget`, optional enhancements (`self_consistency`, `meta_prompting`, `self_refine`, non-mandatory `chain_of_verification`) are pruned in reverse priority; **mandatory verification is never pruned**. If the minimum mandatory strategy still exceeds the budget, the router returns `INFEASIBLE`.

## 4. Trade-Offs and Limitations

- **Static estimates**: Call and token ranges are planning heuristics, not runtime enforcement guarantees.
- **No empirical optimality claim**: Rule-based routing enforces structural prerequisites and avoids known failure modes (overengineering simple prompts, consensus on creative tasks, claiming external verification without retrieval). Live comparative effectiveness across prompt variants remains unverified after the 30-request pilot (`26` provider failures) and the executed 3-request diagnostic (`diagnostic-v1_20261215T113509Z`: `3` requests, `2` valid PIR responses, `1` HTTP `429` rate-limit failure against an `8000` TPM quota, `4,313` reported tokens).
- **Keyword-assisted feature detection**: Although combined with structural PIR counts (`instructions`, `secondary_objectives`, `task_complexity`, `verification_requirements`), subtle natural-language cues outside the documented phrase lists may classify a trait conservatively as `"no"` or `"unknown"`.
