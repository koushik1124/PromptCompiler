# Technique Implementations (`src/promptcompiler/engine/techniques/`)

Each technique module implements the documented mechanism of its prompting methodology rather than embedding a technique label in prose. All nine techniques carry `implementation_status = "implemented_individual"` in [registry.py](../src/promptcompiler/routing/registry.py).

---

## 1. Direct Prompting (`direct.py`)
- **Background**: Standard zero-shot execution preserving explicit user requirements without intermediate stages.
- **Algorithm & Stages**: `direct_execute` (`1` call) -> optional JSON validation if structured output requested.
- **Why it qualifies**: Direct single-pass execution with no hidden decomposition, sampling, or refinement.
- **Call count**: `1`.
- **Failure modes**: Single-pass errors on multi-step dependencies; no post-hoc verification.
- **When NOT to use**: Multi-step dependent reasoning, mandatory verification, or complex constrained specs.
```text
msg = [system(template + envelope), user(wrap_untrusted(instruction, context))]
output = ctx.call("direct_execute", msg)
if wants_json: validate json.loads(output)
```

## 2. Meta-Prompting (`meta.py`)
- **Background**: Adapted from Suzgun & Kalai (2024), *Meta-Prompting*.
- **Algorithm & Stages**:
  1. `meta_generate_prompt` (`1` call) -> `MetaPromptArtifact` JSON.
  2. Deterministic validation (`0` calls): checks for policy-override phrases and mandatory constraint retention.
  3. `meta_execute_prompt` (`1` call): runs validated guidance beneath the immutable Protected Constraint Envelope (or runs `meta_fallback_execute` if invalid and `fallback_to_direct_on_meta_invalid=True`).
- **Adaptations**: Uses a strict typed JSON scaffold + deterministic constraint validator instead of free-form model orchestration.
- **Call count**: `2` (`1` on validation failure without fallback).
- **Failure modes**: Stage 1 may drop a constraint; mitigated by Stage 2 gate.
- **When NOT to use**: Simple self-contained tasks where `Direct Prompting` avoids `+1` scaffold call.
```text
artifact = ctx.call_structured("meta_generate_prompt", pir, MetaPromptArtifact)
if missing_constraints(artifact) or override_detected(artifact):
    return VALIDATION_FAILED (unless fallback_to_direct_on_meta_invalid)
return ctx.call("meta_execute_prompt", [envelope, validated_guidance, task])
```

## 3. Dynamic Few-Shot (`few_shot.py`)
- **Background**: Adapted from Brown et al. (2020), *Language Models are Few-Shot Learners*.
- **Algorithm & Stages**:
  1. Deterministic selection (`0` calls): filters user-supplied examples and curated `few_shot_library-v1.json` by category/format, scores via normalized token Jaccard + format/category bonus, prioritizes user-supplied examples, enforces `top_k_examples` and `example_token_budget`. Fails explicitly with `UNMET_PREREQUISITE` if none match.
  2. `few_shot_execute` (`1` call) with selected examples wrapped in `<untrusted_data>`.
- **Adaptations**: Lightweight lexical Jaccard ranking without a vector database.
- **Call count**: `1` (`0` if `UNMET_PREREQUISITE`).
- **When NOT to use**: When no compatible examples exist or task is purely creative.
```text
candidates = user_supplied + parsed_pir_context + curated_library
ranked = sort(compatible(candidates), key=(-jaccard_plus_bonus, -is_user, id))
selected = take_within_budget(ranked, top_k, example_token_budget)
if empty(selected): return UNMET_PREREQUISITE
return ctx.call("few_shot_execute", [selected, task])
```

## 4. Contrastive Prompting (`contrastive.py`)
- **Background**: Adapted from Chia et al. (2023), *Contrastive Chain-of-Thought Prompting*.
- **Algorithm & Stages**:
  1. Deterministic pair selection (`0` calls): constructs rule-derived contrasts from negative PIR constraints (`is_constructed=True`) and selects compatible pairs from `contrastive_library-v1.json`. Returns `UNMET_PREREQUISITE` if no meaningful contrast applies.
  2. `contrastive_execute` (`1` call) labeling negative patterns `[UNACCEPTABLE OUTPUT TO AVOID]`.
- **Adaptations**: Uses explicit acceptable/unacceptable boundary pairs + rule-derived constraints rather than contrastive CoT rationales alone.
- **Call count**: `1` (`0` if `UNMET_PREREQUISITE`).
- **When NOT to use**: Unconstrained tasks without format/negative boundaries.
```text
pairs = construct_rule_contrasts(pir.explicit_constraints) + compatible_curated_pairs(pir)
if empty(pairs): return UNMET_PREREQUISITE
return ctx.call("contrastive_execute", [label_avoid(pairs), task])
```

## 5. Least-to-Most (`least_to_most.py`)
- **Background**: Adapted from Zhou et al. (2022), *Least-to-Most Prompting*.
- **Algorithm & Stages**:
  1. `ltm_decompose` (`1` call) -> `DecompositionPlan`.
  2. Deterministic DAG validator (`0` calls): checks duplicate IDs, unknown deps, cycles, and `max_subproblems`.
  3. Sequential `ltm_solve_<id>` (`K` calls in topological order): injects ONLY `depends_on` solutions.
  4. `ltm_synthesize` (`1` call): synthesizes final answer from accumulated solutions.
- **Call count**: `2 + K` (`3..6` for `K=1..4`).
- **Failure modes**: Early subproblem errors propagate downstream; invalid DAG aborts safely.
- **When NOT to use**: Single-step tasks or tasks without dependent subproblems.
```text
plan = ctx.call_structured("ltm_decompose", task, DecompositionPlan)
ordered = topo_sort_validate(plan, max_subproblems)
for sub in ordered:
    sol[sub.id] = ctx.call_structured(sub.id, [sub, sol[d] for d in sub.depends_on])
return ctx.call("ltm_synthesize", [task, sol])
```

## 6. Plan-and-Solve (`plan_and_solve.py`)
- **Background**: Adapted from Wang et al. (2023), *Plan-and-Solve Prompting*.
- **Algorithm & Stages**:
  1. `ps_create_plan` (`1` call) -> `ExecutionPlanArtifact` (`variables_and_inputs`, `ordered_steps`, `constraint_checks`).
  2. Deterministic plan validation (`0` calls) against PIR mandatory constraints.
  3. `ps_execute_plan` (`1` call) executing the validated plan in one pass.
- **Distinction vs Least-to-Most & Adaptation**: Unlike Least-to-Most, Plan-and-Solve executes the whole plan in a single downstream pass rather than separate chained subproblem calls. This two-call adapted variant is **not** an exact single-call reproduction of Wang et al. (2023).
- **Call count**: `2`.
- **When NOT to use**: Simple tasks, or tasks requiring per-subproblem intermediate evaluation (`Least-to-Most`).
```text
plan = ctx.call_structured("ps_create_plan", task, ExecutionPlanArtifact)
validate_constraints(plan, pir)
return ctx.call("ps_execute_plan", [plan, task])
```

## 7. Self-Consistency (`self_consistency.py`)
- **Background**: Adapted from Wang et al. (2022), *Self-Consistency*.
- **Algorithm & Stages**:
  1. Domain & count guard (`0` calls): rejects creative/non-comparable domains (`allow_creative_self_consistency=False`) and `< 3` candidates.
  2. `sc_candidate_1..N` (`N` concurrent independent calls via `asyncio.gather` + `ExecutionContext`): zero cross-candidate visibility; returns `CandidateAnswer(reasoning_summary, final_answer)`.
  3. Deterministic normalization (JSON canonicalization, numeric normalization, normalized text) and majority vote with explicit tie detection.
- **Call count**: `N` (`3..candidate_count`).
- **Failure modes**: Majority agreement does not guarantee factual truth; ties are flagged rather than hidden.
- **When NOT to use**: Open-ended creative writing/video or tight budgets (`< 3` calls).
```text
if creative or non_comparable or N < 3: return UNMET_PREREQUISITE
cands = await gather(*(ctx.call_structured(f"sc_{i}", identical_prompt) for i in 1..N))
votes = Counter(normalize(c.final_answer) for c in cands)
return majority_or_flagged_tie(votes)
```

## 8. Chain-of-Verification (`chain_of_verification.py`)
- **Background**: Adapted from Dhuliawala et al. (2023), *Chain-of-Verification*.
- **Algorithm & Stages**:
  1. Capability gate (`0` calls): if external evidence verification is mandatory, returns `UNSUPPORTED_CAPABILITY` because Milestone 3 has no external retrieval executor.
  2. `cove_initial_draft` (`1` call).
  3. `cove_plan_verifications` (`1` call) -> up to `max_verification_questions`.
  4. `cove_answer_<id>` (`Q` concurrent factored calls without `initial_draft`, or `1` joint call if `factored_verification=False`).
  5. `cove_compare_and_revise` (`1` call) -> `VerificationRevision` classifying claims as `verified | contradicted | uncertain | unresolved`.
- **Call count**: `3 + Q` factored (`4..7` for `Q=1..4`) or `4` joint.
- **When NOT to use**: Tasks lacking verifiable claims/constraints, or external-only fact checks without retrieval.
```text
if external_verification_required: return UNSUPPORTED_CAPABILITY
draft = ctx.call("cove_initial_draft", task)
qs = ctx.call_structured("cove_plan_verifications", [task, draft])
ans = await gather(*(ctx.call_structured(q, [task_only, q]) for q in qs))
return ctx.call_structured("cove_compare_and_revise", [draft, ans])
```

## 9. Self-Refine (`self_refine.py`)
- **Background**: Adapted from Madaan et al. (2023), *Self-Refine*.
- **Algorithm & Stages**:
  1. `sr_initial_draft` (`1` call).
  2. Loop up to `max_refinement_iterations`:
     - `sr_feedback_<k>` (`1` call) -> `RefinementFeedback` (`actionable_issues`, `missing_constraints`). Stops if empty.
     - `sr_refine_<k>` (`1` call) -> revised draft. Stops if `norm(refined) == norm(previous)` (no-change detection) or if budget runs out.
- **Adaptations**: Uses structured actionable issues without arbitrary numeric "quality scores".
- **Call count**: `2..(1 + 2 * max_refinement_iterations)` (`2..5` for `iters=2`).
- **When NOT to use**: Trivial prompts or tasks with zero actionable feedback criteria.
```text
draft = ctx.call("sr_initial_draft", task)
for k in 1..max_iters:
    fb = ctx.call_structured(f"sr_feedback_{k}", [task, criteria, draft])
    if not fb.actionable_issues and not fb.missing_constraints: break
    if remaining_budget < 1: break
    next_draft = ctx.call(f"sr_refine_{k}", [task, draft, fb])
    if norm(next_draft) == norm(draft): break
    draft = next_draft
```
