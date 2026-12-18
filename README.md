# PromptCompiler

An intent-aware prompt engineering platform that combines language-model analysis, adaptive technique selection and technique-specific execution.

Start with a task, inspect or edit the engineered prompt, then decide whether to spend model calls running it. Compare the result with the original instruction alongside latency, reported tokens and calls.

## Product demonstration

**Try locally** · Select Instant, enter `Translate hello into French.` and choose Engineer prompt. Inspect the selected strategy and copy the result. Run and Compare are separate, optional operations.

![Local dashboard before engineering, using mocked service metadata](docs/dashboard.png)

## Why select a strategy?

Adding instructions to a clear translation can add cost and distort intent. A calculation with dependent steps can benefit from explicit intermediate results. PromptCompiler identifies the objective, constraints, context, ambiguities and output format, then selects a proportional method. The dashboard shows the reasoning behind that choice and the expected call range.

- **Instant** uses deterministic analysis and construction without inference. **Smart** can use a model for both steps and discloses deterministic fallback.
- Edit or restore the generated prompt, add context, answer clarifications, copy Markdown or export it. History and bookmarks are local to the browser.
- Run a single prompt or a bounded multi-stage technique. Compare adds an independent baseline. Markdown, code and KaTeX share a renderer.

## Architecture

```mermaid
flowchart LR
  A[User input] --> B[Intent analysis]
  B --> C[Technique selection]
  C --> D[Prompt construction]
  D --> E[Editable engineered prompt]
  E --> F[Optional execution]
  F --> G[Result and usage]
  A --> H[Optional baseline comparison]
  H --> G
  F --> I[Groq adapter]
  H --> I
  B -. Smart .-> I
  D -. Smart .-> I
```

The React dashboard calls FastAPI's lightweight engineer/run path. Generating a strategy description runs no downstream methodology. Single-prompt runs use the edited text. Multi-stage executors use the original task, context and validated stage templates. Editing a strategy description does not replace its execution graph.

The separate development [compiler runtime](docs/prompt-compiler.md) analyzes a Prompt Intermediate Representation (PIR), checks evidence, routes strategies and compiles bounded execution plans. Its graph and experiment endpoints are unavailable in production.

## Prompting methodologies

Call counts below describe execution after engineering. They exclude the optional comparison baseline. A technique can stop early if prerequisites fail.

| Method | When and why | Implementation and cost | Limitation |
|---|---|---|---|
| Direct Prompting | Clear translation or rewrite | Minimal framing, one generation | No independent verification |
| Meta-Prompting | Tasks needing tailored guidance | Generate and validate instructions, then execute, typically two calls | Missing constraints can block execution |
| Dynamic Few-Shot | Stable formats with relevant examples | Select supplied or curated examples locally and generate once | Depends on example quality and fit |
| Contrastive Prompting | Explicit exclusions or style boundaries | Include acceptable and unacceptable examples in a shared prompt | Pairs demonstrate constraints, not facts |
| Least-to-Most | Dependent calculations | Validate a dependency graph, solve up to four nodes, synthesize, 3–6 calls | Earlier mistakes can propagate |
| Plan-and-Solve | Multi-part design or planning | Validate a generated plan, then execute it, two calls | Plan quality constrains the result |
| Self-Consistency | Questions with comparable answers | Sample three candidates and aggregate normalized answers | Ties and shared errors remain possible |
| Chain-of-Verification | Claims requiring review | Draft, plan up to four checks, answer and revise, up to seven calls | No external retrieval in this prototype |
| Self-Refine | Writing with actionable criteria | Draft and alternate feedback with up to two revisions, up to five calls | Can stop without improvement |

## Examples and observations

Recorded locally with Instant mode, from `Translate hello into French.`

```text
Task: Translate the requested text accurately while preserving meaning and tone.
Output Format: Return only the translation without extra commentary.

Request: Translate hello into French.
```

Warehouse instruction from a recorded dashboard comparison

> A warehouse contains 800 items. 15% are damaged, 25% of the remaining items are reserved, and the rest are sold at ₹350 each. Calculate the total sales revenue.

Illustrative engineered guidance — calculate undamaged inventory, subtract reservations from that inventory, then multiply the sold units by the price. Show the total in rupees.

| Observed path | Answer | Latency | Tokens | Calls |
|---|---|---:|---:|---:|
| Original | ₹178,500 | 937 ms | 313 | 1 |
| Least-to-Most | ₹178,500 | 11.16 s | 3,815 | 6 |

Both answers were correct. The extra stages increased cost and latency. This single user-recorded comparison cannot establish a general accuracy improvement. No paid inference was used in release preparation.

## Engineering decisions

- Evidence grounding rejected unsupported explicit PIR entries. The analyzer distinguishes literal requirements from inferred guidance. Historical responses without raw evidence cannot establish a specific field failure.
- Duplicate constraints and instruction counts inflated routing complexity. Exact deduplication and dependency checks allow proportionate strategies. Structural JSON checks cannot prove factual accuracy. See the [offline replay](docs/routing-recovery-v2.md).
- A JSON provider default reached numerical synthesis. Final stages now select their response format explicitly. The original HTTP 400 message was unavailable, so its precise cause remains unresolved.
- Lightweight intent analysis keeps the original input locally instead of requiring the model to echo it. Simple tasks can skip construction. Rate limits, explicit fallbacks and usage counters make resource trade-offs visible.

## Stack and repository

Python 3.11, FastAPI, Pydantic v2, asyncio, HTTPX and Groq. React 19, TypeScript, Vite, Tailwind, React Markdown and KaTeX. Pytest, Ruff, mypy, Vitest and Testing Library.

| Path | Contents |
|---|---|
| `src/promptcompiler/` | API, product workflow, strategies, provider, packaged prompts and compiler |
| `frontend/` | Dashboard and UI tests |
| `tests/` | Backend tests and sanitized fixtures |
| `experiments/` | Historical research and evaluation tools |
| `docs/`, `scripts/` | Design notes, deployment, recovery and smoke checks |

## Local setup

Use Python 3.11 and Node 24. Replace `REPOSITORY_URL` with the actual clone URL after publication. Start with a fresh clone. Keep existing local environment files if already configured.

### Windows PowerShell

```powershell
git clone REPOSITORY_URL PromptCompiler
cd PromptCompiler
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn promptcompiler.api:app --host 127.0.0.1 --port 8000
```

### Linux and macOS

```bash
git clone REPOSITORY_URL PromptCompiler
cd PromptCompiler
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
cp .env.example .env
.venv/bin/python -m uvicorn promptcompiler.api:app --host 127.0.0.1 --port 8000
```

In a second terminal on either platform run `cd frontend`, `npm ci` and `npm run dev`. Open http://127.0.0.1:5173. Vite proxies local requests unless `VITE_API_BASE_URL` is set. Instant works with an empty key. Set `GROQ_API_KEY` only on the server to enable billable operations. Keep development bound to loopback.

## Public API

| Method and route | Request | Response highlights |
|---|---|---|
| GET `/health` | None | `{"status":"ok"}` |
| GET `/api/v1/techniques` | None | `router_version` and nine technique definitions |
| POST `/api/v1/engineer` | `{"prompt":"Translate hello into French.","use_llm_analysis":false}` | `engineered_prompt`, `detected_intent`, `selected_techniques`, `engineering_usage` |
| POST `/api/v1/run` | `{"prompt":"Translate hello into French.","engineered_prompt":"Translate hello into French.","include_baseline":false}` | `execution_status`, `response`, `reported_usage`, `provider_calls` |

Set `use_llm_analysis` to true for Smart. To compare, use `include_baseline:true` on Run and check `baseline_comparison` separately. Check execution status even on HTTP 200. Budgets and provider usage are separate. Unknown token usage stays unknown. See [public policy](SECURITY.md).

## Testing and deployment

Activate the environment. Run `ruff check .`, `ruff format --check .`, `mypy --strict src tests` and `python -m pytest -q`. In `frontend` run `npm ci`, `npm run typecheck`, `npm run test` and `npm run build`. [Local release evidence](docs/production-checklist.md) records the test counts and remaining checks.

The [deployment guide](docs/deployment.md) covers a single Render worker and a Vercel Vite build. See [troubleshooting](docs/troubleshooting.md) for rollback.

## Security, privacy and limitations

Anonymous public access is restricted to four routes. Keys stay server-side. Smart and execution can send prompts, context and examples to Groq. Instant sends input to the backend. Avoid sensitive material, especially on shared browsers. Local history persists until cleared or removed by the browser. In-memory limits reset at restart. Generated text can be inaccurate. A model response is untrusted content.

## Roadmap

Evaluate strategy cost and correctness on larger held-out sets, measure bundle splitting on mobile, and revisit shared rate accounting before horizontal scaling.

## Author

Koushik Yadagiri · [GitHub](https://github.com/koushik1124) · [LinkedIn](https://www.linkedin.com/in/koushik-yadagiri-bb3a14218)

## License

No license has been assigned. Contact the owner before reuse.
