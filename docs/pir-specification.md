# PIR 1.0

PIR is a strict, frozen Pydantic model. Use `PIR.model_validate_json(payload)` and `pir.model_dump_json()` for a round trip. Use `PIR.model_json_schema()` for the structural contract. All fields are required. Extra keys are rejected. Arrays preserve order and become tuples internally. Empty arrays mean no entries identified. Material unknowns belong in ambiguities.

Each requirement contains nonblank text, source (explicit or inferred), strength (mandatory or preference) and rationale. An explicit entry quotes a contiguous substring verbatim and carries a null rationale. An inference requires a nonblank reason. Strength records obligation independently of provenance. Classification labels are analyzer judgments.

| Field | Meaning |
| --- | --- |
| schema_version | Literal 1.0 string owned by the application |
| original_instruction | Exact submitted text including whitespace, 1–12,000 characters with some non-whitespace |
| primary_objective | Main outcome requirement or null when missing |
| secondary_objectives | Additional outcome requirements |
| instructions | Ordered action requirements |
| task_category | writing, creative_video, software_engineering, research, analysis, other or unknown |
| task_complexity | simple, moderate, complex or unknown |
| input_requirements | Requirements with availability provided, missing or unknown |
| available_context | Verbatim background excerpts |
| explicit_constraints | User restrictions or preferences with explicit source |
| inferred_constraints | Implied restrictions with inferred source |
| output_requirements | Deliverable, format or presentation requirements |
| success_criteria | Conditions the result should satisfy |
| ambiguities | Category, nonblank detail, blocking boolean and nullable question |
| contradictions | Distinct verbatim first and second excerpts with a nonblank explanation |
| assumptions | Proposed defaults as nonblank text, separate from user requirements |
| verification_requirements | Checks to perform on the eventual result |
| required_external_capabilities | Needed tools, data access or other capabilities |
| execution_budget_preferences | Time, cost or token requirements preserving original units |

Only blocking ambiguities carry a nonblank question. A null goal requires a blocking missing_objective. A supplied goal excludes that category. A missing input requires missing_context or missing_external_resources, blocking for mandatory inputs. Contradictions require a blocking conflicting_requirements entry and the category requires contradiction evidence. Other categories are undefined_output_format, unclear_constraints and unspecified_target_audience. The enclosing API response collects blocking questions in order and sets clarification_required when any exist.

Cross-field validators enforce category presence, without matching each gap to an individual item. Quote checks establish occurrence only. They cannot prove correct interpretation, completeness or necessity of inferences. The provider receives the Extraction subset without original_instruction and schema_version.
