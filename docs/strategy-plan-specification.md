# Strategy Plan Specification (`StrategyPlan` v1.0)

`StrategyPlan` is a strict, frozen Pydantic `Contract` produced by `route_strategy()` in `src/promptcompiler/routing/router.py` and returned by `POST /api/v1/route`.

## Top-Level Fields

| Field | Type | Description |
| --- | --- | --- |
| `schema_version` | `"1.0"` | StrategyPlan schema version |
| `router_version` | `"strategy-router-v1"` | Deterministic router version |
| `pir_reference` | `dict[str, str]` | `schema_version`, `task_category`, and 16-char SHA-256 prefix of `original_instruction` |
| `extracted_features` | `TaskFeatures` | Deterministic feature profile extracted from the PIR |
| `routing_status` | `READY \| CLARIFICATION_REQUIRED \| INFEASIBLE` | Routing outcome |
| `selected_techniques` | `tuple[TechniqueId, ...]` | Selected techniques (empty unless `READY`) |
| `excluded_techniques` | `tuple[ExcludedTechnique, ...]` | All non-selected techniques with status and rule-based reasons |
| `applicability_results` | `tuple[TechniqueApplicability, ...]` | Full applicability audit across all 9 registered techniques |
| `selection_rationale` | `tuple[str, ...]` | Rule-based explanations for the routing decision |
| `required_capabilities` | `tuple[str, ...]` | External capabilities extracted from the PIR |
| `proposed_stages` | `tuple[ProposedStage, ...]` | Ordered proposed execution DAG (`executed: false` on every stage; empty unless `READY`) |
| `stage_dependencies` | `dict[str, tuple[str, ...]]` | Stage ID -> upstream dependency stage IDs |
| `expected_model_call_range` | `tuple[int, int]` | `(min_calls, max_calls)` including analysis call when `include_analysis_in_budget=true` |
| `estimated_token_overhead` | `tuple[int, int]` | `(min_tokens, max_tokens)` planning estimate |
| `execution_budget` | `RoutingConfig` | Budget limits and `available_capabilities` used for this plan |
| `analysis_included_in_budget` | `bool` | Whether the Milestone-1 analysis call (`1` call, `900–2200` tokens) is counted inside `execution_budget` |
| `budget_feasible` | `bool` | Whether `expected_model_call_range[1]`, `estimated_token_overhead[1]`, and stage count fit within `execution_budget` |
| `clarification_required` | `bool` | `true` when `routing_status == CLARIFICATION_REQUIRED` |
| `clarification_questions` | `tuple[str, ...]` | Blocking clarification questions copied from the PIR |
| `unmet_prerequisites` | `tuple[str, ...]` | Blocking inputs, unmet capabilities, or unmet technique prerequisites |
| `infeasibility_reasons` | `tuple[str, ...]` | Explanations when `routing_status == INFEASIBLE` |
| `limitations` | `tuple[str, ...]` | Explicit planner disclaimers (planning-only status, static estimates, budget scope) |

## Routing Outcomes

1. **`READY`**: Feasible strategy exists; `proposed_stages` contains an acyclic execution plan with `executed = false`.
2. **`CLARIFICATION_REQUIRED`**: Blocking ambiguities, unresolved contradictions, null objective, or missing mandatory inputs exist. `selected_techniques` and `proposed_stages` are empty.
3. **`INFEASIBLE`**: Mandatory capabilities, mandatory external verification, or minimum mandatory stages cannot be satisfied within `available_capabilities` or `execution_budget`. `selected_techniques` and `proposed_stages` are empty.
