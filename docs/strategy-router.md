# Strategy Router (`strategy-router-v1`)

The Milestone 2 Adaptive Prompting Strategy Router transforms a validated [PIR 1.0](pir-specification.md) and a `RoutingConfig` into a deterministic, budget-aware `StrategyPlan` without issuing any LLM calls.

> **Execution boundary:** Milestone 2 performs **planning only**. All nine registered prompting techniques have `implementation_status = "registered_unimplemented"`, and every stage in `proposed_stages` carries `executed = false`.

## Pipeline Overview

```text
PIR 1.0 + RoutingConfig
   │
   ▼
extract_features()           ──► TaskFeatures (explicit vs inferred, tri-state yes/no/unknown)
   │
   ▼
evaluate_applicability()     ──► 9 independent TechniqueApplicability records
   │
   ▼
route_strategy()
   ├── Blocking ambiguity / contradiction / missing mandatory input ──► CLARIFICATION_REQUIRED
   ├── Unmet mandatory capability or blocked mandatory verification  ──► INFEASIBLE
   └── Feasible composition + shared-stage DAG + budget check        ──► READY (or INFEASIBLE if mandatory minimum exceeds budget)
```

## Key Design Decisions

1. **Deterministic & reproducible**: Identical `PIR` and `RoutingConfig` inputs always produce identical `StrategyPlan` outputs. Zero LLM calls and zero heuristic random sampling occur during routing.
2. **Least-complex satisfying strategy**: Simple, self-contained tasks route to `direct_prompting` rather than incurring unnecessary decomposition, consensus, or refinement overhead.
3. **Hard constraint preservation**: Mandatory verification (`verification_is_mandatory` or `evidence_requirements`) and mandatory external capabilities are never silently dropped to fit a tight budget; if they cannot be satisfied, the router returns `INFEASIBLE`.
4. **Shared-stage accounting**: Single-prompt transformations (`dynamic_few_shot`, `contrastive_prompting`) attach to the primary generation stage (`0` extra model calls). Multi-stage post-generation techniques (`chain_of_verification`, `self_refine`) share the preceding baseline draft instead of double-counting generation calls.

## HTTP API Endpoints

- `GET /api/v1/techniques` — Returns the 9 registered `TechniqueDefinition` records with `"executable": false` and `implementation_status: "registered_unimplemented"`.
- `POST /api/v1/route` — Accepts `{"pir": <PIR>, "config": <RoutingConfig>}` and returns a validated `StrategyPlan`. Requires zero Groq credentials and makes zero outbound provider calls.

## Why Direct Prompting Is Preferable on Simple Tasks

On tasks such as `"Translate 'Good morning, how are you?' into Spanish."` (`route-01`), `"Write a brief thank-you email to a colleague for reviewing my draft."` (`route-02`), or `"Write a Python helper function that reverses a list of integers."` (`route-08`):
- There are no dependent subproblems requiring `least_to_most` or `plan_and_solve`.
- Adding `meta_prompting` or `self_refine` increases token cost and latency (`2–4` extra calls) with no demonstrable benefit and introduces risk of over-constraining or drifting from simple user intent.
- `self_consistency` on creative tasks (`route-12`) has no meaningful consensus across open-ended poems.

## Related Documents

- [Technique Registry](technique-registry.md)
- [Strategy Plan Specification](strategy-plan-specification.md)
- [Routing Methodology](routing-methodology.md)
