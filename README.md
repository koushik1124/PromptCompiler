<h1 align="center">PromptCompiler</h1>

<p align="center"><strong>Which prompting technique is worth the extra model calls?</strong></p>
<p align="center">Turn a rough instruction into an editable prompt. See why a strategy was chosen,<br>then compare both answers side by side with their latency, tokens and model calls.</p>

<p align="center">
  <a href="#nine-prompting-techniques"><img alt="9 prompting techniques" src="https://img.shields.io/badge/techniques-9-9284eb?style=flat-square"></a>
  <a href="#quickstart"><img alt="Instant mode uses zero model calls" src="https://img.shields.io/badge/Instant-0%20model%20calls-16856b?style=flat-square"></a>
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-366998?style=flat-square&logo=python&logoColor=white"></a>
  <a href="src/promptcompiler/api.py"><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-087f73?style=flat-square&logo=fastapi&logoColor=white"></a>
  <a href="frontend/"><img alt="React and TypeScript" src="https://img.shields.io/badge/React-TypeScript-2563a6?style=flat-square&logo=react&logoColor=61dafb"></a>
</p>

<p align="center">
  <a href="#one-question-two-runs"><strong>See the comparison</strong></a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#how-it-works">Architecture</a> &nbsp;·&nbsp;
  <a href="#api">API</a> &nbsp;·&nbsp;
  <a href="docs/deployment.md">Deploy</a>
</p>

## One question, two runs

> A warehouse contains 800 items. 15% are damaged, 25% of the remaining items are reserved, and the rest are sold at ₹350 each. Calculate the total sales revenue.

| Prompt | Answer | Time | Reported tokens | Model calls |
| :--- | ---: | ---: | ---: | ---: |
| Original | **₹1,78,500** | **937 ms** | **313** | **1** |
| Least-to-Most | **₹1,78,500** | 11.16 s | 3,815 | 6 |

**The direct prompt was the better choice here.** Both runs correctly applied the 25% reservation to the 680 undamaged items. Breaking the problem into smaller steps used 12.2× as many tokens and produced the same answer.

These are downstream measurements from one recorded comparison with `qwen/qwen3.8-27b`. They exclude prompt construction. Other tasks may benefit from decomposition.

## Inside the workspace

![PromptCompiler’s dark workspace with the prompt editor, Instant and Smart modes, and sample tasks](docs/dashboard.png)

*Local dashboard with sample service metadata. The comparison above comes from a separate live run.*

1. **Engineer** a prompt in Instant or Smart mode. Add context if it changes the task.
2. Open **Behind the prompt** to inspect the detected intent, preserved constraints and technique selection.
3. **Edit, copy or export** the result. You can stop here without paying for downstream inference.
4. **Run** the selected strategy or **Compare** it against the original instruction. Check both answers alongside execution time, token usage and call count.

### What changes when the task changes?

| You ask for… | What the engine can do |
| --- | --- |
| A short WhatsApp follow-up | Keep the request brief and preserve the channel. |
| A Python code review without attaching the function | Produce a reusable template with `[PASTE PYTHON FUNCTION HERE]`. Ask for the code before execution. |
| A backend that survives a database outage | Use Plan-and-Solve to surface failure modes, recovery paths and trade-offs. |

<details>
<summary><strong>See a real transformation · From one sentence to a design brief</strong></summary>

**Original**

> Design a backend that handles thousands of requests during database outages.

**Smart mode · Plan-and-Solve** — excerpts from the generated prompt

> **Workload Boundaries:** Define the specific read/write ratios and identify which endpoints are critical for availability during an outage.
>
> **Edge-Case Checks:** Identify potential failure modes (e.g., cache stampedes, queue overflow, stale data serving) and mitigation strategies.
>
> **Failure Mode Analysis:** A table mapping specific failure scenarios to their corresponding mitigation strategies.

**What to review before using it** — The full draft interpreted “thousands of requests” as concurrent traffic. Confirm whether the target is simultaneous connections, requests per second or total volume. This is why the prompt stays editable.

</details>

## Quickstart

**Try Instant mode without an API key.** Use Python 3.11, Node.js 24 and Git. Start with a fresh clone.

```sh
git clone https://github.com/koushik1124/PromptCompiler.git
cd PromptCompiler
```

**Terminal 1 · Start FastAPI** — choose your platform.

<details open>
<summary>Windows PowerShell</summary>

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
if (!(Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m uvicorn promptcompiler.api:app --host 127.0.0.1 --port 8000
```

</details>

<details>
<summary>macOS and Linux</summary>

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
test -f .env || cp .env.example .env
.venv/bin/python -m uvicorn promptcompiler.api:app --host 127.0.0.1 --port 8000
```

</details>

**Terminal 2 · Start the dashboard** — from the repository root.

```sh
cd frontend
npm ci
npm run dev
```

Open [the workspace](http://127.0.0.1:5173), select **Instant**, enter the warehouse question above and click **Engineer prompt**. Vite proxies local API requests when `VITE_API_BASE_URL` is unset.

> [!TIP]
> To enable model calls, set `GROQ_API_KEY` and a supported `GROQ_MODEL` in the **root** `.env`, then restart FastAPI. Keep credentials out of the frontend. Smart, Run and Compare can consume provider quota.

## How it works

| Engineering mode | Intent analysis | Prompt construction | Model calls before Run |
| --- | --- | --- | ---: |
| **Instant** | Local rules | Technique-specific templates | 0 |
| **Smart** | Model-assisted | Model-assisted when useful | Up to 2 before retries |

Both modes use Python rules to select techniques. Smart discloses when it falls back to local rules.

```mermaid
flowchart TD
    A["Instruction and context"] --> B{"Mode"}
    B -->|Instant| C["Local analysis"]
    B -->|Smart| D["Model-assisted analysis"]
    C --> E["Select a technique"]
    D --> E
    E --> F["Build an editable prompt"]
    F -->|Copy or export| G["Reusable prompt"]
    F -->|Run or compare| H["Execute selected strategy"]
    A -->|Compare only| I["Run original prompt"]
    H --> J["Responses, latency, tokens and calls"]
    I --> J
```

**Engineering and execution are separate.** A single-prompt run uses your edited text. Multi-stage methods use the original task, context and validated stage templates. Editing the displayed plan leaves those stage definitions unchanged.

The dashboard uses the [lightweight workflow](src/promptcompiler/engineer.py). The separate [research compiler](docs/prompt-compiler.md) turns a typed Prompt Intermediate Representation into a bounded execution plan. Its development endpoints are disabled in production.

## Nine prompting techniques

The call counts below cover downstream execution only. Compare adds a baseline call. Some methods can share a generation step or stop early.

| Technique | When it helps | Execution |
| --- | --- | --- |
| Direct | A clear translation or short rewrite | One generation |
| Dynamic Few-Shot | Relevant examples clarify an output pattern | Select examples locally, generate once |
| Contrastive | A valid example and a near miss clarify a constraint | Add both to a shared prompt |
| Meta-Prompting | The task needs specialized instructions | Generate instructions, validate and execute, typically 2 calls |
| Plan-and-Solve | A design needs an ordered approach | Plan, then solve in 2 calls |
| Least-to-Most | Later calculations depend on earlier answers | Solve dependent subproblems and synthesize in 3–6 calls |
| Self-Consistency | Candidate answers can be compared reliably | Sample 3 candidates by default and vote |
| Chain-of-Verification | A draft contains claims worth checking | Draft, ask questions, check and revise in up to 7 calls |
| Self-Refine | A draft can improve against specific criteria | Alternate feedback and revision in up to 5 calls |

Agreement can reproduce a shared error. Internal verification has no live retrieval, and a valid JSON response can still contain incorrect facts.

## Engineering notes

<details>
<summary><strong>Why the router stopped treating five instructions as five steps</strong></summary>

A single invoice extraction had five instruction fragments and three formatting constraints. Counting repeated constraints twice and treating each fragment as a dependent action produced a 7–13 call estimate. Deduplicating requirements and assigning syntax and type checks to Python brought the offline replay to **two simulated calls**, including analysis. [Read the replay](docs/routing-recovery-v2.md).

</details>

<details>
<summary><strong>Why a correct paraphrase failed validation</strong></summary>

The research analyzer labeled “total_eur is a number” as a direct quotation of “numeric total_eur.” The meaning was preserved, but the quotation was inaccurate. Contrastive examples in [analyzer-v2](src/promptcompiler/prompts/analyzer-v2.txt) teach the model to distinguish a literal quote from a derived requirement, even when both are mandatory.

</details>

<details>
<summary><strong>Why a numerical answer inherited JSON mode</strong></summary>

The intermediate steps needed structured responses. The final answer inherited the same provider default, even when the user requested ordinary text. Final stages now select the response format explicitly. The original HTTP 400 lacked enough diagnostic detail to prove the precise cause.

</details>

## API

| Public route | Purpose |
| --- | --- |
| `GET /health` | Check service readiness without calling Groq |
| `GET /api/v1/techniques` | Read the technique registry and router version |
| `POST /api/v1/engineer` | Return intent, selected techniques, an editable prompt and engineering usage |
| `POST /api/v1/run` | Execute a strategy and optionally return a baseline comparison |

<details>
<summary><strong>Try the API with Python</strong></summary>

With the backend running and the virtual environment active, this example uses zero provider calls.

```python
import httpx

response = httpx.post(
    "http://127.0.0.1:8000/api/v1/engineer",
    json={"prompt": "Translate hello into French.", "use_llm_analysis": False},
)
response.raise_for_status()
result = response.json()
print(result["selected_techniques"])
print(result["engineered_prompt"])
```

For Smart, set `use_llm_analysis` to true. For comparison, set `include_baseline` to true on Run. Inspect `execution_status` and `baseline_comparison` separately, even after HTTP 200. Missing token counts indicate unknown usage.

</details>

## Development and deployment

[Backend](src/promptcompiler/) · [React dashboard](frontend/) · [Tests](tests/) · [Experiments](experiments/) · [GitHub Actions](https://github.com/koushik1124/PromptCompiler/actions/workflows/ci.yml)

<details>
<summary><strong>Run the offline checks</strong></summary>

From the repository root with the Python virtual environment active:

```sh
ruff check .
ruff format --check .
mypy --strict src tests
python -m pytest -q
cd frontend
npm ci
npm run typecheck
npm run test
npm run build
```

The [release checklist](docs/production-checklist.md) records local results. See GitHub Actions for the current hosted checks.

</details>

Deploy FastAPI to Render with one worker and the Vite frontend to Vercel. [Deployment guide](docs/deployment.md) · [Troubleshooting and rollback](docs/troubleshooting.md)

**Privacy and limits.** Instant sends input to your backend. Smart and execution can send prompts, examples and context to Groq. History stays in browser storage until cleared. Avoid sensitive material on shared devices. In-memory limits reset when the server restarts. Review the [access policy](SECURITY.md) before public deployment.

**Next experiment.** Which tasks benefit enough from multiple model calls to justify the extra latency? Compare accuracy and token use across a larger held-out dataset.

---

Built by **Koushik Yadagiri** · [GitHub](https://github.com/koushik1124) · [LinkedIn](https://www.linkedin.com/in/koushik-yadagiri-bb3a14218)

No license has been assigned. Contact the author before reuse.
