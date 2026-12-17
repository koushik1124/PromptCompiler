# Milestone 5 Evaluation Report — m5-pilot-v1

- **Split**: `dev` (3 cases)
- **Modes**: B0, B1, P1
- **Model**: `qwen/qwen3.8-27b` (retries=0, seed=42)
- **Global Attempts Used**: 8 / 25 (locally blocked: 0)
- **Global Reported Tokens**: 7096 / 40000 (calls missing usage: 3)
- **Early Stop / Budget Exhaustion**: Early stop after 2 consecutive rate-limit failures (reconciled from raw logs).
- **Human Review Status**: `pending` (blind A/B/C comparison sheet generated in `blind_review.json`)

## Mode Comparison Summary

| Mode | Attempted | Completed | Truncated | E2E Success | Obj Correctness (Cond.) | Constraint Adherence (Cond.) | Clarification Acc | Attempts | Locally Blocked | Tokens | Mean Latency (s) | Provider Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 3 | 2 | 0 | 66.7% | 50.0% (n=2) | 50.0% (n=2) | 100.0% (n=2) | 3 | 0 | 344 | 13.823 | 1 |
| B1 | 2 | 0 | 0 | 0.0% | N/A (n=0) | N/A (n=0) | N/A (n=0) | 2 | 0 | 4495 | 13.867 | 0 |
| P1 | 3 | 0 | 0 | 0.0% | N/A (n=0) | N/A (n=0) | N/A (n=0) | 3 | 0 | 2257 | 23.151 | 2 |

## Case-Level Results

### `m5-dev-01` (simple_translation)
- Instruction: `Translate 'Where is the nearest train station?' into Spanish cleanly, using at most 12 words.`
- **B0**: status=`PROVIDER_FAILED`, techniques=[], attempts=1, tokens=None, correctness=None, constraints=None, output=None
  - Failure/Stop Reason: `Provider failure (rate_limit): Rate limited (HTTP 429, code=rate_limit_exceeded)`
- **B1**: Not executed
- **P1**: status=`PROVIDER_FAILED`, techniques=[], attempts=1, tokens=None, correctness=None, constraints=None, output=None
  - Failure/Stop Reason: `Provider failure (rate_limit): Rate limited (HTTP 429, code=rate_limit_exceeded)`

### `m5-dev-02` (structured_extraction)
- Instruction: `Extract vendor_name, invoice_number, and total_eur as a raw JSON object with numeric total_eur and zero markdown fences from the billing notice: 'Northwind Freight issued invoice INV-4092 for 1280 EUR payable net 30.'`
- **B0**: status=`COMPLETED`, techniques=[], attempts=1, tokens=176, correctness=True, constraints=True, output="{\"vendor_name\":\"Northwind Freight\",\"invoice_number\":\"INV-4092\",\"total_eur\":1280}"
- **B1**: status=`VALIDATION_FAILED`, techniques=[], attempts=1, tokens=2238, correctness=None, constraints=None, output=None
  - Failure/Stop Reason: `B1 PIR analysis schema validation failed: 9 error(s).`
- **P1**: status=`PROVIDER_FAILED`, techniques=[], attempts=1, tokens=None, correctness=None, constraints=None, output=None
  - Failure/Stop Reason: `Provider call timed out`

### `m5-dev-03` (multi_step_arithmetic)
- Instruction: `A warehouse packs 18 crates holding 12 sensors each and 7 crates holding 20 sensors each. After inspecting the shipment, 26 faulty sensors are removed, and the remaining sensors are sold at 4 USD each. Calculate the remaining sensor count and gross revenue in USD, and output JSON with keys remaining_units and gross_revenue_usd.`
- **B0**: status=`COMPLETED`, techniques=[], attempts=1, tokens=168, correctness=False, constraints=False, output="```json\n{\n  \"remaining_units\": 318,\n  \"gross_revenue_usd\": 1272\n}\n```"
- **B1**: status=`VALIDATION_FAILED`, techniques=[], attempts=1, tokens=2257, correctness=None, constraints=None, output=None
  - Failure/Stop Reason: `B1 PIR analysis schema validation failed: 7 error(s).`
- **P1**: status=`VALIDATION_FAILED`, techniques=[], attempts=1, tokens=2257, correctness=None, constraints=None, output=None
  - Failure/Stop Reason: `Analyzer output failed PIR schema validation: 7 error(s).`

## Unresolved Limitations & Methodological Caveats
- Statistical significance claims are prohibited for small pilot samples.
- Subjective criteria remain `pending` independent blind human evaluation in `blind_review.json`.
- Cumulative token ceiling is checked post-call; attempt limits and input estimates are reserved pre-call.
