# Portfolio Case Study Template 02: Multi-Step Reasoning

> **Status**: Template prepared for Milestone 5 (`m5-dev-03`). Simulated architecture metrics shown below are labeled `SIMULATED_FAKE_PROVIDER_OUTPUT`.

## 1. Original Task
Compute net unit inventory and gross revenue across weighted batches minus faulty removals, returning structured JSON (`remaining_units`, `gross_revenue_usd`).

## 2. Baseline Response (`B0` / `B1` Placeholder)
- **B0 (Raw Direct)**: `[PENDING LIVE RUN]`
- **B1 (Structured Direct)**: `[PENDING LIVE RUN]`

## 3. Selected Prompting Strategy (`P1`)
- Reference simulated composition (`demo-04`): `[contrastive_prompting, least_to_most, self_consistency]`.

## 4. Compiled Execution Graph
`select_contrastive_pairs -> construct_prompt -> decompose_task -> solve_subproblems -> generate_candidates -> aggregate_candidates -> validate_final_output`

## 5. Relevant Intermediate Artifacts (Simulated Baseline)
- Subproblem decomposition graph (`s1 -> s2`) solved sequentially.
- Mutually isolated `CandidateAnswer` draws without cross-candidate visibility, aggregated via normalized majority vote.
- Shared-plan dependence disclosure recorded in `semantic_limitations`.

## 6. Final Response
- **Simulated Reference (`demo-04`, `SIMULATED_FAKE_PROVIDER_OUTPUT`)**: `'$94.50'` (`9` actual provider attempts when `max_candidate_generations=5`).
- **Live Run (`m5-dev-03`)**: `[PENDING AUTHORIZED PILOT]`

## 7. Measurable Differences
- `[PENDING LIVE RUN]` Compare arithmetic accuracy and JSON compliance vs. `B0` / `B1`.

## 8. Additional Execution Cost
- Multi-stage decomposition + sequential candidates trade higher latency and token cost against single-call baselines (`H5`). Exact live figures: `[PENDING LIVE RUN]`.

## 9. Limitations
- Self-Consistency voting cannot convert systematically flawed reasoning across all candidates into factual correctness; candidates sharing an upstream plan remain partially coupled.
