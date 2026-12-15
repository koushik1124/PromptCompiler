# Model Capability Profiles and Provider Configuration

Milestone 4 introduces `ModelCapabilityProfile` (`src/promptcompiler/providers/capabilities.py`) and explicit `GenerationOptions` (`src/promptcompiler/providers/base.py`) so model parameters and restrictions are verified rather than assumed.

## Capability Profile Contract (`ModelCapabilityProfile`)

| Field | Description |
| --- | --- |
| `provider`, `model` | Provider (`"groq"`, `"fake"`) and exact model identifier. |
| `known` | `True` only for explicitly profiled models; unverified models remain `False`. |
| `supported_response_formats` | Subset of `("json_schema", "json_object", "text")`. |
| `structured_output_support` | `"json_schema_strict"`, `"json_object_only"`, `"text_only"`, or `"unknown"`. |
| `supports_temperature`, `supports_top_p`, `supports_max_output_tokens` | `"yes"`, `"no"`, or `"unknown"`. |
| `context_window_tokens`, `max_output_tokens_limit` | Explicit `int` when verified, otherwise `None` (never fabricated). |
| `supported_message_roles` | Supported chat roles (currently `("system", "user")`). |
| `known_restrictions` | Documented operational constraints (e.g., observed rate-limit bucket). |

## Verified Configuration Baseline

- `("groq", "qwen/qwen3.8-27b")`:
  - `supported_response_formats = ("json_object", "text")`, `structured_output_support = "json_object_only"` (strict `json_schema` explicitly rejected before transport with `InvalidRequestError`).
  - `supports_temperature = "yes"`, `supports_top_p = "unknown"`, `supports_max_output_tokens = "yes"`.
  - Context window and max output limit remain `None` (unverified).
  - Restriction note records the 8,000 TPM bucket observed during the Milestone 1.2 diagnostic.
- Unrecognized model IDs: `known = False`, `structured_output_support = "unknown"`, numeric limits `None`, and an explicit warning is appended to `CompiledPlan.compilation_warnings`.

## Provider Parameter Transmission (`GroqProvider`)

`GroqProvider.complete(system, user, schema, *, options: GenerationOptions | None = None)` validates requested options via `validate_options_against_profile()` and transmits supported fields directly in the HTTP JSON payload:
- `model`, `temperature`, `top_p`, `max_completion_tokens` (mapped from `options.max_output_tokens` / `ExecutionBudget.max_output_tokens_per_call`), and `response_format`.
- Legacy 3-argument callers (`complete(system, user, schema)`) remain backwards-compatible when `options=None`.
