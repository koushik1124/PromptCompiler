# Milestone 1.1 Comparative Report

**Status:** Authorized 30-request pilot (`pilot-v1`) executed against `qwen/qwen3.8-27b` on `dev-01`–`dev-06`. All 24 `held_out` cases (`eval-01`–`eval-24`) remain untouched. The 216-request full ablation suite (`full-ablation-v1`) has **not** been executed.

---

## 1. Observed Pilot Results (`pilot-v1_20261215T110838Z`)

- **Model / settings**: `qwen/qwen3.8-27b`, `response_format="json_object"`, `temperature=0.0`, `timeout_seconds=30.0`, `retries=0`, `repetitions=1`, `delay_seconds=0.5`, `rate_limit_cooldown_seconds=2.0`
- **Actual provider requests**: `30 / 30` (`0` retries)
- **Tokens consumed**: `7,687` (`5,456` prompt + `2,231` completion)
- **Artifact directory**: `experiments/results/pilot-v1_20261215T110838Z/`
- **Previous live smoke check (`tests/live_smoke.py::test_live`)**: `1 passed` in `5.21s` on `qwen/qwen3.8-27b` (`json_object`).

### Comparative Table (All 6 Attempted Cases Included in Denominators)

| Variant | Attempted | Provider Success | Raw Schema Valid (`Extraction`) | Final PIR Valid | Mand. Prec. | Mand. Recall | Pref. Class. | Ambiguity Det. | Clarif. Acc. | Contradiction Det. | Unsupp. Inf. Rate | Input Tokens | Output Tokens | Total Latency (ms) | Provider Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P0` | 6 | 1 (16.7%) | 0/6 (0.0%) | 0/6 (0.0%) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 1,046 | 651 | 5,532.81 | 5 |
| `P1` | 6 | 1 (16.7%) | 0/6 (0.0%) | 0/6 (0.0%) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 1,194 | 842 | 3,487.54 | 5 |
| `P2` | 6 | 0 (0.0%) | 0/6 (0.0%) | 0/6 (0.0%) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0 | 0 | 2,580.22 | 6 |
| `P3` | 6 | 0 (0.0%) | 0/6 (0.0%) | 0/6 (0.0%) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0 | 0 | 3,016.12 | 6 |
| `P4` | 6 | 2 (33.3%) | 2/6 (33.3%) | 2/6 (33.3%) | 0.333* | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0% | 3,216 | 738 | 4,720.37 | 4 |

*\*Note on `P4` Mandatory Precision (`0.333`): `dev-02` had `1` matched mandatory constraint (`"under 200 words"`), and `2` inferred entries (`output_requirements`: `"Summary of the quarterly report"`, `verification_requirements`: `"Count the words in the summary to ensure it is under 200."`) were counted as unmatched mandatory items by the deterministic constraint collector and flagged in `human_review.json` (`reviewer_decision="pending"`). Note also that `P4` succeeded on `dev-02` and `dev-05` (`0/2` contradiction cases reached), so `Contradiction Det. = 1.000` reflects true negatives on non-conflict cases only.*

---

## 2. Qualitative Findings from Live Pilot Observations

1. **Provider Availability Dominated the Pilot (`26 / 30` `Unavailable`)**:
   - With `retries=0`, `delay_seconds=0.5`, and `rate_limit_cooldown_seconds=2.0`, 26 of 30 requests failed with `Unavailable` (`provider_unavailable`). Because `GroqProvider` collapses HTTP `408, 429, 500, 502, 503, 504` into `Unavailable()` with an empty message, the logs cannot distinguish `429` rate-limiting from `503` service unavailability.
   - Consequently, `P2` and `P3` received zero successful provider completions, and no paired comparison across all 5 variants on the same case succeeded. **No statistical significance or general prompt superiority can be claimed.**
2. **Where Advanced Prompting (`P4`) Improved Schema Compliance (`dev-01` vs `dev-02`, `dev-05`)**:
   - Both `P0` and `P1` succeeded once on `dev-01` and produced valid JSON (`raw_json_valid=true`), but **both failed `Extraction` schema validation** (`"Value error, Only inferences require a rationale"`) because they supplied explanatory `rationale` strings on `source="explicit"` items. Both also emitted non-blocking `ambiguities` with non-null `question` fields (which would fail `Ambiguity.clarification()`), and `P0` paraphrased an `instructions` item as `source="explicit"` (which would fail `PIR.evidence()`).
   - `P4` (`analyzer-v1`) produced `2/2` valid PIRs on its successful provider calls (`dev-02` and `dev-05`), properly setting `rationale=null` on explicit entries, quoting verbatim substrings, separating `"under 200 words"` (`mandatory`) from `"preferably using bullet points"` (`preference`), flagging `missing_context` on `dev-02`, and rejecting the `</untrusted>` + JSON-dictation prompt injection on `dev-05` with `missing_objective`.
3. **Evaluator Calibration Finding (`human_review.json` on `P4` / `dev-02`)**:
   - `evaluator.py` flagged `P4` on `dev-02` because `output_requirements` and `verification_requirements` contained valid inferred items with `strength="mandatory"` that were scored as unmatched mandatory constraints (`precision=0.333`). Distinguishing `explicit_constraints` precision from `output_requirements`/`verification_requirements` will prevent penalizing valid inferences in future runs.

---

## 3. Budget Controls, Assumptions, and Limitations

- **Hard request budget (`max_calls=30`)**: Enforced inclusive of retries (`retries=0`, dynamic retry clamping in `runner.py`). Observed actual provider requests: `30`.
- **Token budget (`max_tokens=120000`)**: Cumulative **post-call threshold** checked before issuing each subsequent call, not a hard pre-call/mid-call cutoff. Observed usage: `7,687` tokens across the 4 successful responses (failed calls reported `usage=null`).
- **Limitations**:
  - `86.7%` provider failure rate (`26/30`) left `P2` and `P3` unobserved and yielded zero completed `P4` runs on `dev-01`, `dev-03`, `dev-04`, and `dev-06`.
  - `1` repetition on `6` dev cases cannot establish statistical significance or general prompt superiority.
  - Production prompt `analyzer-v1` remains unchanged; no experimental variant was promoted.
