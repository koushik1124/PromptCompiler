# PromptCompiler Milestone 1.1 — Experiments

This directory holds all artifacts for Milestone 1.1 (Live Prompt Validation and Ablation Study) without modifying the Milestone 1 production default (`analyzer-v1`).

## Contents

- [prompt-audit.md](prompt-audit.md): Line-by-line audit of `src/promptcompiler/prompts/analyzer-v1.txt`, runtime message construction, and redundancies/tensions.
- [schema-audit.md](schema-audit.md): Audit of conditional schema guidance, observed `P0`/`P1` failures, and rules omitted from JSON Schema.
- [pilot-v1-corrected-report.md](pilot-v1-corrected-report.md): Corrected offline re-evaluation of the `pilot-v1` raw responses and metric definition changes.
- [methodology.md](methodology.md): Benchmark design, evaluation metrics, human-review protocol, and experiment execution bounds.
- [comparative-report.md](comparative-report.md): Observed results, assumptions, limitations, and hypotheses under test.
- [prompts/variants.json](prompts/variants.json) and `prompts/*.txt`: Progressive variants (`P0`–`P4`) and leave-one-out ablations of `P4` (`P4_no_few_shot`, `P4_no_contrastive`, `P4_no_evidence`, `P4_no_clarification`).
- [datasets/benchmark_v1.json](datasets/benchmark_v1.json): 30 manually authored cases (6 `dev` + 24 `held_out`) across 12 evaluation phenomena.
- [configs/pilot_v1.json](configs/pilot_v1.json): Pilot run config (6 dev cases `dev-01`..`dev-06` x 5 progressive variants = 30 planned calls, `retries=0`, `max_calls=30`).
- [configs/diagnostic_v1.json](configs/diagnostic_v1.json): Minimal 3-request diagnostic config (`P4` on `dev-01, dev-03, dev-04`, `max_calls=3`, `retries=0`, `delay_seconds=5.0`); executed in `results/diagnostic-v1_20261215T113509Z/` (`3` requests, `2` valid PIRs, `1` HTTP `429` rate limit, `4,313` tokens).
- [configs/full_ablation_v1.json](configs/full_ablation_v1.json): Full ablation suite config (24 held-out cases x 9 variants = 216 planned calls).
- `results/`: Incrementally persisted JSONL/JSON records per run (`config_snapshot.json`, `raw_results.jsonl`, `evaluations.jsonl`, `human_review.json`, `summary.json`).

## Dry-Run Commands

```powershell
python -m promptcompiler.experiments.runner --config experiments/configs/pilot_v1.json
python -m promptcompiler.experiments.runner --config experiments/configs/full_ablation_v1.json
```

Live execution requires explicit `--execute-live --approve-live` flags and configured `GROQ_API_KEY` / `GROQ_MODEL` environment variables.
