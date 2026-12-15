# Conditional Schema Guidance Audit

**Audited failures:** `P0` (`raw_results.jsonl:1`) and `P1` (`raw_results.jsonl:2`) on `dev-01` (`qwen/qwen3.8-27b`, `response_format="json_object"`).  
**Preserved baselines:** `src/promptcompiler/prompts/analyzer-v1.txt` and `experiments/prompts/P0.txt`–`P4*.txt` remain unmodified.

---

## 1. Observed `P0` and `P1` Validation Failures

Both `P0` and `P1` produced syntactically valid JSON (`raw_json_valid=true`) on `dev-01`, yet both failed Pydantic `Extraction` validation (`extraction_schema_invalid`) with the exact same error:

> `Value error, Only inferences require a rationale`

Specifically:
- **`P0` (`dev-01`)**:
  - Set `primary_objective = {"text": "Draft a thank-you email to a mentor after a career chat.", "source": "explicit", "strength": "mandatory", "rationale": "The user explicitly requested the drafting of a specific type of email."}` -> violated `Requirement.provenance()`.
  - Set `instructions[0]` and `instructions[1]` to paraphrased text (`"The email should be addressed to a mentor."`, `"The email should thank the mentor for a career chat."`) with `source: "explicit"` and non-null `rationale` -> would also violate `PIR.evidence()` verbatim substring checks.
  - Emitted `ambiguities[0]` and `ambiguities[1]` with `blocking: false` AND non-null `question` strings -> violates `Ambiguity.clarification()`.
- **`P1` (`dev-01`)**:
  - Set `primary_objective = {"text": "Draft a thank-you email to a mentor after a career chat.", "source": "explicit", "strength": "mandatory", "rationale": "The user explicitly requested the creation of a specific type of email."}` -> violated `Requirement.provenance()`.
  - Emitted `ambiguities[0]` and `ambiguities[1]` with `blocking: false` AND non-null `question` strings -> violates `Ambiguity.clarification()`.
  - Marked `input_requirements` (`"Mentor's name"`, `"Sender's name"`) as `availability: "missing", strength: "mandatory"` while leaving `blocking: false` on `ambiguities` -> violates `Extraction.consistency()`.

---

## 2. Four-Layer Validation Hierarchy

| Layer | Enforced by | What it guarantees | What it CANNOT guarantee |
| --- | --- | --- | --- |
| **1. JSON Syntax Validity** | `json.loads()` (and provider `json_object` decoding) | Output parses as a JSON object without prose wrappers. | Key names, value types, enums, or conditional rules. |
| **2. JSON Schema Validity** | `Extraction.model_json_schema()` (sent in system prompt; enforced at decoding only if `response_format="json_schema"`) | Exact schema keys (`required`, `additionalProperties: false`), field types (`boolean`, `string | null`, `array`), and enum literals (`source`, `strength`, `category`). | Cross-field or conditional invariants (`if source == "explicit" then rationale is null`), semantic accuracy, or verbatim quoting. |
| **3. Pydantic Conditional Validators** | `Requirement.provenance()`, `Ambiguity.clarification()`, `Extraction.consistency()` (`src/promptcompiler/pir.py`) | Conditional co-occurrence rules: provenance/rationale pairing, blocking/question pairing, `explicit_constraints`/`inferred_constraints` source matching, null-objective/conflict/missing-input gap rules. | Whether quoted spans actually appear in `original_instruction`, or whether classifications are semantically accurate. |
| **4. PIR Semantic & Grounding Invariants** | `PIR.evidence()` (`src/promptcompiler/pir.py`) + human benchmark evaluation | Every `source="explicit"` text, `available_context` entry, and `contradictions` span is an exact contiguous substring of `original_instruction`, and conflict spans are distinct. | Completeness, necessity of inferences, non-hallucination in `assumptions`/`inferred_*`, or question quality. |

---

## 3. Conditional Validation Rules Missing from Generated JSON Schema

`Extraction.model_json_schema()` represents `Requirement.rationale` as `anyOf: [{"type": "string"}, {"type": "null"}]` and `Ambiguity.question` as `anyOf: [{"type": "string"}, {"type": "null"}]`. It omits all six conditional rules below:

1. **`Requirement.provenance()` (`pir.py:51-55`)**:
   `(source == "inferred") == (rationale is not None)` — JSON Schema allows `source: "explicit"` with a string `rationale` (the root failure in both `P0` and `P1`).
2. **`Ambiguity.clarification()` (`pir.py:68-72`)**:
   `blocking == (question is not None)` — JSON Schema allows `blocking: false` with a non-null `question` (observed in both `P0` and `P1`).
3. **`Extraction.consistency()` source partitioning (`pir.py:102-105`)**:
   Every item in `explicit_constraints` must have `source == "explicit"`, and every item in `inferred_constraints` must have `source == "inferred"`.
4. **`Extraction.consistency()` objective/gap coupling (`pir.py:108-112`)**:
   `primary_objective is None` requires blocking `missing_objective`; supplied `primary_objective` forbids `missing_objective`.
5. **`Extraction.consistency()` conflict/gap coupling (`pir.py:113-117`)**:
   Non-empty `contradictions` requires blocking `conflicting_requirements`; empty `contradictions` forbids `conflicting_requirements`.
6. **`Extraction.consistency()` missing-input coupling (`pir.py:118-122`)**:
   `input_requirements` with `availability == "missing"` requires `missing_context` or `missing_external_resources` (blocking when `strength == "mandatory"`).
7. **`PIR.evidence()` grounding (`pir.py:130-144`)**:
   Verbatim contiguous substring presence in `original_instruction` and `conflict.first != conflict.second` (inherently input-dependent; cannot be expressed in a static schema).

---

## 4. Non-Intrusive Future Proposals (Not Applied in Milestone 1.2)

- **Proposal A (Prompt-only rule isolation)**: Because `P0` and `P1` lacked `Use source explicit and rationale null` and `Ask one specific question per blocker, null otherwise`, adding an isolated schema-conformance ablation variant (e.g., `P1_schema_rules`) in a future milestone would quantify how much concise provenance/clarification rules alone reduce `Extraction` rejections without full `P4` few-shot tokens.
- **Proposal B (Discriminated union schema in PIR v2)**: Future PIR schema versions could model `ExplicitRequirement` (`source: Literal["explicit"]`, `rationale: Literal[None]`) vs `InferredRequirement` (`source: Literal["inferred"]`, `rationale: Text`) and `BlockingAmbiguity` vs `NonBlockingAmbiguity` as Pydantic discriminated unions (`oneOf` / `anyOf` in JSON Schema), making provenance and blocking rules visible directly inside the JSON Schema contract without weakening validation.
- **Proposal C (`json_schema` response_format evaluation)**: Benchmark `response_format="json_schema"` vs `"json_object"` on compatible Groq models to separate structural decoding errors from conditional semantic errors.
