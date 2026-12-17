# Milestone 5 Evaluation Report — m5-p1-recovery-v2

- **Split**: `dev` (1 cases)
- **Modes**: P1
- **Model**: `qwen/qwen3.8-27b` (retries=0, seed=42)
- **Global Attempts Used**: 1 / 5 (locally blocked: 0)
- **Global Reported Tokens**: 3265 / 12000 (calls missing usage: 0)
- **Early Stop / Budget Exhaustion**: None
- **Human Review Status**: `pending` (blind A/B/C comparison sheet generated in `blind_review.json`)

## Mode Comparison Summary

| Mode | Attempted | Completed | Truncated | E2E Success | Obj Correctness (Cond.) | Constraint Adherence (Cond.) | Clarification Acc | Attempts | Locally Blocked | Tokens | Mean Latency (s) | Provider Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 1 | 0 | 0 | 0.0% | N/A (n=0) | N/A (n=0) | N/A (n=0) | 1 | 0 | 3265 | 14.687 | 0 |

## Case-Level Results

### `m5-dev-02` (structured_extraction)
- Instruction: `Extract vendor_name, invoice_number, and total_eur as a raw JSON object with numeric total_eur and zero markdown fences from the billing notice: 'Northwind Freight issued invoice INV-4092 for 1280 EUR payable net 30.'`
- **P1**: status=`INFEASIBLE`, techniques=[], attempts=1, tokens=3265, correctness=None, constraints=None, output=None
  - Failure/Stop Reason: `Unresolved mandatory verification: Validate that the output parses as a JSON object.; Unresolved mandatory verification: Verify that the 'total_eur' field is a number.; Unresolved mandatory verification: Check that the output string does not contain markdown fence characters.`

## Unresolved Limitations & Methodological Caveats
- Statistical significance claims are prohibited for small pilot samples.
- Subjective criteria remain `pending` independent blind human evaluation in `blind_review.json`.
- Cumulative token ceiling is checked post-call; attempt limits and input estimates are reserved pre-call.
