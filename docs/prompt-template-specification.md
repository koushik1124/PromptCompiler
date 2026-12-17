# Prompt Template Specification (`src/promptcompiler/prompts/techniques/`)

All Milestone 3 technique prompts are stored as versioned JSON files separate from Python execution code and loaded via `load_technique_template()` in `src/promptcompiler/engine/templates.py`.

## Template Schema (`TechniqueTemplate`)

| Field | Purpose |
| --- | --- |
| `template_id` | Stable identifier including version suffix (e.g., `meta_prompting-v1`) |
| `version` | Semantic version string (`"1.0"`) |
| `technique_id` | Target `TechniqueId` enum value |
| `purpose` | Concise statement of what the template achieves |
| `required_inputs` | Required PIR / context inputs |
| `output_contract` | Expected prose or typed JSON schema contract |
| `prompting_methodology` | Behavioral mechanism & research adaptation summary |
| `failure_modes` | Known prompt-level failure risks |
| `constraint_preservation_approach` | How mandatory constraints remain authoritative |
| `known_limitations` | Explicit scope and semantic bounds |
| `stages` | Mapping of stage key -> concrete system instructions |

## Packaged Templates and Libraries

1. `direct_prompting-v1.json`
2. `meta_prompting-v1.json`
3. `dynamic_few_shot-v1.json` (+ `few_shot_library-v1.json`)
4. `contrastive_prompting-v1.json` (+ `contrastive_library-v1.json`)
5. `least_to_most-v1.json`
6. `plan_and_solve-v1.json`
7. `self_consistency-v1.json`
8. `chain_of_verification-v1.json`
9. `self_refine-v1.json`

The default [analyzer-v2.txt](../src/promptcompiler/prompts/analyzer-v2.txt) and historical [analyzer-v1.txt](../src/promptcompiler/prompts/analyzer-v1.txt) remain separate from technique templates.
