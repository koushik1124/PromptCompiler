# Portfolio Case Study Template 01: Constraint-Heavy Structured Extraction

> **Status**: Template populated from Milestone 4 deterministic simulation (`SIMULATED_FAKE_PROVIDER_OUTPUT`). Do **not** populate with live evaluation claims until an authorized live run completes.

## 1. Original Task
Extract vendor_name, invoice_number, and total_eur as a raw JSON object with numeric `total_eur` and zero markdown fences from a billing notice (`m5-dev-02` pilot structure).

## 2. Baseline Response (`B0` / `B1` Placeholder)
- **B0 (Raw Direct)**: `[PENDING LIVE RUN OR REFERENCE SIMULATION]`
- **B1 (Structured Direct w/ PIR Envelope)**: `[PENDING LIVE RUN]`

## 3. Selected Prompting Strategy (`P1`)
- Reference simulated demonstration: `demo-02-fewshot-contrastive` -> `[direct_prompting, dynamic_few_shot, contrastive_prompting]`.

## 4. Compiled Execution Graph
`[select_examples, select_contrastive_pairs] -> construct_prompt -> primary_generate -> validate_final_output`

## 5. Relevant Intermediate Artifacts (Simulated Baseline)
- Inlined few-shot selection (`0` extra LLM calls) and positive-vs-negative raw JSON contrast pairs (flagging markdown fences and string currency symbols as unacceptable).
- `eliminated_redundant_operations`: `separate_few_shot_generation_call`, `separate_contrastive_generation_call`.

## 6. Final Response
- **Simulated Reference (`demo-02`, labeled `SIMULATED_FAKE_PROVIDER_OUTPUT`)**: `'{"product": "Mechanical Keyboard", "price": 129}'`
- **Live Run (`m5-dev-02`)**: `[PENDING AUTHORIZED PILOT]`

## 7. Measurable Differences
- `[PENDING LIVE RUN]` Compare raw JSON parse validity, fence exclusion, and exact field accuracy across `B0`, `B1`, and `P1`.

## 8. Additional Execution Cost
- **Simulated Call Overhead**: Reduced from `(4, 4)` standalone calls to `(2, 2)` compiled calls via shared `construct_prompt`.
- **Live Call/Token/Latency Overhead**: `[PENDING LIVE RUN]`

## 9. Limitations
- Small pilot sample cannot generalize broadly; deterministic JSON rules verify structure/fields without proving semantic edge cases beyond regex/type bounds.
