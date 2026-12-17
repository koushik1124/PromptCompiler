# Routing proportionality and P1 recovery

The [offline P1 replay](routing-recovery-v2-replay.json) completed in two simulated calls under the original five-attempt ceiling. The analyzer completion and its usage came from the [successful v2 fixture](../tests/fixtures/pir_evidence_v2.json). A fake provider supplied the final output without reporting generation usage. A virtual clock recorded the 30-second pacing interval. No network request was made.

## What changed

| Signal | [Previous replay](analyzer-v2-routing-replay.json) | Corrected replay |
| --- | --- | --- |
| Objective and complexity | One, simple | One, simple |
| Mandatory constraints counted | Six | Six raw, three distinct |
| Sequential dependency | Yes, five instruction entries | No evidence of a consumed intermediate result |
| Decomposable | Yes, instruction and constraint counts | No |
| Verification | Mandatory internal model checking | Three mandatory structural checks |
| Candidate after pruning | Contrastive, Least-to-Most, Chain-of-Verification | Direct with Contrastive |
| Returned strategy | Infeasible, empty | Ready, both selected |
| Estimated calls including analysis | 7–13 | 2 |
| Router token budget calculation | 2,950–9,700 using a static analysis estimate | 3,545 reported plus 450–1,600 estimated |
| Compiled plan | No executable stages | 3,545 reported plus 400–1,300 estimated |

The pre-change router assumed 900–2,200 analysis tokens. Substituting the observed 3,545 into that historical estimate gives 5,595–11,045 for its retained candidate. This arithmetic comparison is not measured generation usage. Router estimates use technique overhead ranges. The compiler estimates individual operations after sharing prompt construction. Missing complete analysis usage retains the static planning fallback. The report distinguishes observed analysis, estimated future tokens and provider usage with missing calls.

## Rules and boundaries

- [Feature extraction](../src/promptcompiler/routing/features.py) deduplicates exact explicit text across constraints, output requirements and execution budget preferences. Mandatory strength wins a repeat. The original PIR keeps every entry, rationale, conflict and source. Dependency detection looks for a prior result consumed by a later action or a staged mathematical operation. Independent objectives remain separately visible. Instruction and formatting counts cannot establish sequencing.
- [Verification recognition](../src/promptcompiler/verification.py) and [final validation](../src/promptcompiler/compiler/output_validator.py) share a bounded English output contract. Local coverage requires a recognized obligation and corresponding executable check. The captured obligations map to strict JSON parsing, a numeric field check and a fence prohibition. The validator also checks the required object and named keys. Exact key sets require an explicit restriction. The analyzer's inferred exactness alone does not impose an extra-key ban.
- JSON rejects duplicate keys, malformed syntax, non-finite constants and floating-point overflow. Numeric fields reject strings, nulls and Booleans. Fences around JSON invalidate syntax. Embedded fences are permitted unless forbidden. Named keys of explicitly requested JSON arrays are checked per item. The grammar is deliberately limited and does not interpret arbitrary natural language as a full JSON Schema.
- For supported verbatim context checks, the validator only establishes that the named string occurs in the supplied text. This cannot establish that it is the correct entity. The three inferred factual criteria in this replay remain unverified. A deliberately incorrect but structurally valid answer passes structural checks while retaining those uncertainties. No benchmark answer or model-suggested fact serves as a runtime reference.
- [Applicability](../src/promptcompiler/routing/applicability.py) and [selection](../src/promptcompiler/routing/router.py) keep model-based semantic checks mandatory when required. External checks remain subject to routing and runtime capability gates. Unknown mandatory obligations and recognized ambiguous contracts stop planning. Optional transforms can be pruned for token feasibility. The [compiler](../src/promptcompiler/compiler/compiler.py) and [service](../src/promptcompiler/compiler/service.py) account for observed analysis attempts and usage in addition to future work.
- The four compiled stages select contrasts, construct the prompt, generate the answer and run final validation. Only generation needs another provider call. A new live analysis may produce a different PIR and therefore a different feasible strategy or a rejection.

## Regression expectations

The baseline suite passed 146 tests and reproduced the old 7–13-call rejection. Only the old rejection expectation in [test_recovery_replay_uses_original_budget](../tests/test_analyzer_integration.py) changed. That test now supplies a distinct downstream response and requires completion, exact analysis usage, one unreported generation, two attempts, unchanged stage limits and the two selected techniques. The [additional probes](../tests/test_proportional_routing.py) exercise obligation coverage, schema and budget boundaries. No original routing benchmark case or demonstration was edited.

## Controlled recovery

From the repository root, the offline planning command is

```powershell
.\.venv\Scripts\python.exe -m promptcompiler.experiments.m5_runner --config experiments/configs/m5_p1_recovery_v2.json --dry-run
```

The following command requires explicit approval and can incur model charges.

```powershell
.\.venv\Scripts\python.exe -m promptcompiler.experiments.m5_runner --config experiments/configs/m5_p1_recovery_v2.json --approve-live
```

The [configuration](../experiments/configs/m5_p1_recovery_v2.json) selects analyzer-v2, qwen/qwen3.8-27b and one P1 development case. It keeps all stage allowances, sequential execution, zero retries, five attempts, a 30-second interval, first-rate-limit stop, 600-second runtime and 12,000 reported-token threshold. Reported tokens are accounted after each call. The threshold is not a guarantee against a final call crossing it.
