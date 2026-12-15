# Technique Registry (`src/promptcompiler/routing/registry.py`)

`TechniqueRegistry` holds nine typed `TechniqueDefinition` entries validated for unique IDs, valid call/token ranges, valid incompatibility references, and an acyclic dependency graph (`detect_dependency_cycles()`).

All nine techniques now carry `implementation_status = "implemented_individual"` (individually executable inside `promptcompiler.engine`), while multi-technique composition and public execution APIs remain unimplemented (`multi_technique_composition_supported = false`, `executable = false` on `GET /api/v1/techniques`).

## Registered Techniques

| ID | Kind | Calls (Min–Max) | Token Overhead | Prerequisites / Key Conditions | Incompatible With |
| --- | --- | :---: | :---: | --- | --- |
| `direct_prompting` | `single_prompt_transformation` | 1–1 | 0–200 | Clear unblocked objective; no multi-stage triggers | `least_to_most`, `plan_and_solve`, `self_consistency`, `chain_of_verification`, `self_refine` |
| `meta_prompting` | `multi_stage_methodology` | 2–2 (1 scaffold + shared exec) | 450–1300 | Moderate/complex task, `>=2` mandatory constraints, `>=2` objectives, or structured creative scaffolding | — |
| `dynamic_few_shot` | `single_prompt_transformation` | 0–0 incremental (1 standalone) | 200–1200 | Explicit demonstration examples supplied in PIR `available_context` or `provided` `input_requirements` | — |
| `contrastive_prompting` | `single_prompt_transformation` | 0–0 incremental (1 standalone) | 150–500 | Negative constraints, structured output boundary, or `>=2` mandatory non-creative constraints | — |
| `least_to_most` | `multi_stage_methodology` | 3–6 | 900–3600 | `decomposability == yes` AND `sequential_dependencies == yes` | `direct_prompting`, `plan_and_solve` |
| `plan_and_solve` | `multi_stage_methodology` | 2–2 | 600–1800 | `decomposability == yes` with reasoning, planning, complex scope, or engineering/analysis/research | `direct_prompting`, `least_to_most` |
| `self_consistency` | `multi_stage_methodology` | 3–6 | 1200–4500 | `reasoning_requirements == yes`, `objective_answer_comparability == yes`, NOT creative, budget `>=3` | `direct_prompting` |
| `chain_of_verification` | `multi_stage_methodology` | 4–7 (3–6 shared draft) | 1400–4500 | `verification_requirements == yes` OR `evidence_requirements == yes`; retrieval capability if external | `direct_prompting` |
| `self_refine` | `multi_stage_methodology` | 2–5 (1–4 shared draft) | 800–3600 | Actionable quality/verification/structured criteria AND `max_refinement_iterations >= 1` | `direct_prompting` |

## Single-Prompt Transformations vs. Multi-Stage Methodologies

- **`single_prompt_transformation`** (`direct_prompting`, `meta_prompting`, `dynamic_few_shot`, `contrastive_prompting`): Shape the prompt text sent to the model. Except for optional `meta_prompting` scaffolding synthesis (`0–1` call), they execute within the shared generation call (`0` additional model calls).
- **`multi_stage_methodology`** (`least_to_most`, `plan_and_solve`, `self_consistency`, `chain_of_verification`, `self_refine`): Require structured multi-call orchestration (sequential subproblem solving, planning + execution, multi-candidate consensus sampling, verification question-answering + revision, or bounded critique-and-refine loops).

## Research References

- Meta-Prompting: Suzgun & Kalai (2024), *Meta-Prompting: Enhancing Language Models with Task-Agnostic Scaffolding*
- Few-Shot: Brown et al. (2020), *Language Models are Few-Shot Learners*
- Contrastive Prompting: Chia et al. (2023), *Contrastive Chain-of-Thought Prompting*
- Least-to-Most: Zhou et al. (2022), *Least-to-Most Prompting Enables Complex Reasoning in Large Language Models*
- Plan-and-Solve: Wang et al. (2023), *Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models*
- Self-Consistency: Wang et al. (2022), *Self-Consistency Improves Chain of Thought Reasoning in Language Models*
- Chain-of-Verification: Dhuliawala et al. (2023), *Chain-of-Verification Reduces Hallucination in Large Language Models*
- Self-Refine: Madaan et al. (2023), *Self-Refine: Iterative Refinement with Self-Feedback*
