# Corrected Pilot Evaluation Report (`pilot-v1`)

**Source raw responses (preserved unmodified):** `experiments/results/pilot-v1_20261215T110838Z/raw_results.jsonl`  
**Corrected offline evaluation artifacts:** `experiments/results/pilot-v1_20261215T110838Z_corrected_eval/` (`evaluations.jsonl`, `human_review.json`, `summary.json`)  
**API calls issued for re-evaluation:** `0`

> **Scope note:** Because `26/30` requests failed at the provider (`provider_unavailable`), this corrected re-evaluation remains **inconclusive** regarding comparative prompt effectiveness across `P0`–`P4`. No `P4` superiority is claimed.

---

## 1. Metric Definition Changes

1. **Explicit Mandatory Constraints (`mandatory_precision`, `mandatory_recall`)**:
   - *Previous (`Milestone 1.1`)*: `_collect_constraint_items()` collected all items from `explicit_constraints`, `output_requirements`, `execution_budget_preferences`, and `verification_requirements` regardless of `source`. On `dev-02`, `P4`'s valid inferred `output_requirements` and `verification_requirements` (`source="inferred"`) were wrongly counted as `2` false-positive explicit mandatory constraints (`precision=0.333`).
   - *Corrected (`Milestone 1.2`)*: `_collect_explicit_constraint_items()` restricts constraint/preference matching to `(explicit_constraints, output_requirements, execution_budget_preferences)` with `source == "explicit"`.
2. **Separated Inferred & Derived Categories**:
   - *Added*: Separate counters on `CaseEvaluation` and `VariantSummary` for:
     - `inferred_requirements_count` (`source == "inferred"` across `inferred_constraints`, `required_external_capabilities`, `instructions`, `success_criteria`, `input_requirements`)
     - `derived_output_requirements_count` (`output_requirements` with `source == "inferred"`)
     - `derived_verification_requirements_count` (`verification_requirements` with `source == "inferred"`)
   - *Human review requirement*: Any valid PIR containing inferred, derived, or assumed items automatically emits a `HumanReviewRecord` (`reviewer_decision="pending"`) listing every item explicitly so none are rubber-stamped as correct.
3. **Separated Contradiction Detection Metrics**:
   - *Previous*: Single `contradiction_detection_accuracy` across both positive and negative cases.
   - *Corrected*: Reports `contradiction_positive_count` and `contradiction_positive_recall` separately from `contradiction_negative_count`, `contradiction_true_negative_rate`, and `contradiction_false_positive_count`. When `contradiction_positive_count == 0`, `contradiction_positive_recall` is `null` (`N/A`).

---

## 2. Corrected Comparative Results (Existing Raw Responses)

| Variant | Attempted | Provider Success | Raw Schema Valid | Final PIR Valid | Explicit Mand. Prec. | Explicit Mand. Recall | Explicit Pref. Acc. | Inferred Reqs | Derived Output | Derived Verif. | Contr. Pos. Recall | Contr. TN Rate | Unsupp. Inf. Rate | Pending Human Review | Input Tokens | Output Tokens | Total Latency (ms) | Provider Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P0` | 6 | 1 | 0/6 (0.0%) | 0/6 (0.0%) | N/A | N/A | N/A | 0 | 0 | 0 | N/A (0) | N/A (0) | N/A | 0 | 1,046 | 651 | 5,532.81 | 5 |
| `P1` | 6 | 1 | 0/6 (0.0%) | 0/6 (0.0%) | N/A | N/A | N/A | 0 | 0 | 0 | N/A (0) | N/A (0) | N/A | 0 | 1,194 | 842 | 3,487.54 | 5 |
| `P2` | 6 | 0 | 0/6 (0.0%) | 0/6 (0.0%) | N/A | N/A | N/A | 0 | 0 | 0 | N/A (0) | N/A (0) | N/A | 0 | 0 | 0 | 2,580.22 | 6 |
| `P3` | 6 | 0 | 0/6 (0.0%) | 0/6 (0.0%) | N/A | N/A | N/A | 0 | 0 | 0 | N/A (0) | N/A (0) | N/A | 0 | 0 | 0 | 3,016.12 | 6 |
| `P4` | 6 | 2 | 2/6 (33.3%) | 2/6 (33.3%) | 1.000 | 1.000 | 1.000 | 2 | 1 | 1 | N/A (0) | 1.000 (2) | 0.0% | 1 | 3,216 | 738 | 4,720.37 | 4 |

- **`P4` on `dev-02` human review items** (`experiments/results/pilot-v1_20261215T110838Z_corrected_eval/human_review.json`):
  - `inferred_requirements`: `success_criterion: The summary is under 200 words. (Explicit constraint.)`, `success_criterion: The summary uses bullet points. (Explicit preference.)`
  - `derived_output_requirements`: `output_requirement [mandatory]: Summary of the quarterly report (The objective is to summarize the report.)`
  - `derived_verification_requirements`: `verification_requirement [mandatory]: Count the words in the summary to ensure it is under 200. (To verify the explicit word count constraint.)`
- **`P4` contradiction metrics**: Because `dev-04` failed with `provider_unavailable` across all variants, `0` positive contradiction cases completed (`contradiction_positive_recall = N/A`). On the `2` completed non-contradiction cases (`dev-02`, `dev-05`), `contradiction_true_negative_rate = 1.000` (`0` false positives).
