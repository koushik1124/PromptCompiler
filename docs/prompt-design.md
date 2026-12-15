# Analyzer prompt design

[analyzer-v1](../src/promptcompiler/prompts/analyzer-v1.txt) is shipped as package data. Change its filename and the analyzer VERSION together when revising instructions. PIR versions track schema changes separately.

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
