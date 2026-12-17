# Portfolio Case Study Template 03: Cinematic Prompt Engineering

> **Status**: Template prepared for post-pilot held-out evaluation (`m5-eval-07`). Simulated structure below is labeled `SIMULATED_FAKE_PROVIDER_OUTPUT`.

## 1. Original Task
Construct a constrained 12-second 16:9 astronaut storyboard prompt formatted as a Markdown table (`Shot`, `Duration`, `Camera`, `Visual`) without lens brand names.

## 2. Baseline Response (`B0` / `B1` Placeholder)
- **B0 (Raw Direct)**: `[PENDING AUTHORIZED HELD-OUT EVALUATION]`
- **B1 (Structured Direct)**: `[PENDING AUTHORIZED HELD-OUT EVALUATION]`

## 3. Selected Prompting Strategy (`P1`)
- Reference simulated composition (`demo-05`): `[contrastive_prompting, plan_and_solve, meta_prompting, self_refine]`. (`Self-Consistency` explicitly excluded for open-ended creative synthesis.)

## 4. Compiled Execution Graph
`[select_contrastive_pairs, meta_generate_prompt] -> construct_prompt -> create_plan -> execute_plan -> refine_feedback -> refine_apply -> validate_final_output`

## 5. Relevant Intermediate Artifacts (Simulated Baseline)
- Meta-prompt framing validated against Protected Constraint Envelope.
- Format-boundary contrastive pairs distinguishing exact visual specs from fabricated camera/lens brands.
- Early-stopping refinement check (`refine_apply` skipped conditionally when `actionable_issues=[]`).

## 6. Final Response
- **Simulated Reference (`demo-05`, `SIMULATED_FAKE_PROVIDER_OUTPUT`)**: 3-shot JSON storyboard (`5` actual calls, `1,350` simulated tokens).
- **Live Run**: `[PENDING]`

## 7. Measurable Differences
- `[PENDING]` Compare Markdown table compliance, brand omission, duration accounting, and blind human creative-quality scores.

## 8. Additional Execution Cost
- Additional meta-prompt, plan, and refinement stages add call and token overhead relative to `B0` / `B1`.

## 9. Limitations
- Deterministic validators check Markdown table presence and banned brand literals only; timeline arithmetic (`sum == 12s`) and visual coherence require blind human review.
