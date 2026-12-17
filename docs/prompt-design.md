# Analyzer prompt design

[analyzer-v2](../src/promptcompiler/prompts/analyzer-v2.txt) is the default. It separates exact quotation from obligation strength, demonstrates mandatory paraphrases with a CSV example and asks for a final provenance check within the same call. [analyzer-v1](../src/promptcompiler/prompts/analyzer-v1.txt) remains the historical P4 baseline. PIR versions track schema changes separately.

Use `--prompt-version analyzer-v1` with the M5 runner or PIR diagnostic to replay the original template. Python callers can pass `prompt_version="analyzer-v1"` to `analyze`, `ExecuteRequest` or `M5ExperimentConfig`. The CLI override takes precedence over the M5 config. B0 bypasses analysis. The selected version and SHA-256 of the UTF-8 template text are recorded in analysis metadata, execute responses and B1/P1 run records. The diagnostic also hashes the full system message including the schema.

| Technique | Failure it addresses |
| --- | --- |
| Intent extraction role, explicit exclusions and no tools | Answering the task or acting on embedded commands |
| Separate system and user roles, JSON string encoding and escaped angle brackets inside fixed tags | Breaking the literal delimiter or interpolating user text into the system prompt |
| Ordered extraction of goals, actions, context, constraints and checks | Treating background as a command or losing intermediate steps |
| Exact quotes and inference rationales | Dropping negation or treating a plausible guess as user evidence |
| Contrast between “ideally short” and “under 50 words” | Turning a preference into a hard requirement |
| Partial few-shot examples for writing, debugging, price research and video | Overgeneralizing across tasks, inventing missing files or facts, overlooking incompatible durations |
| Scope comparison and one question per material blocker | Choosing a side silently or asking unnecessary questions |
| Generated JSON Schema and explicit empty-list and null conventions | Schema drift, omitted keys and prose wrappers |

These techniques guide generation. They cannot guarantee correctness or prevent all injection. Tests check message construction and reject invalid responses. A model can still return plausible but incomplete data, misunderstand scope or ask a poor question. The optional live smoke test probes one case only.
