# PromptCompiler · Milestone 1

Convert a single instruction into a validated Prompt Intermediate Representation (PIR) and any clarification questions. The service stops at analysis.

## Local development

From the project root with uv and PowerShell, run the first two commands for a fresh installation. Skip them if the project environment is already installed.

```powershell
uv venv --python 3.11 .venv
uv pip install -e '.[dev]'
.\.venv\Scripts\Activate.ps1
ruff check .
ruff format --check .
mypy --strict
python -m pytest -q
```

The suite uses fake completions and HTTPX mock transports. No credentials are needed. See [.env.example](.env.example) for process environment variables. Files named .env are ignored by Git and are not loaded automatically.

```powershell
$env:GROQ_MODEL = Read-Host 'Groq model ID'
$env:GROQ_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Groq key' -AsSecureString)).Password
python -m uvicorn promptcompiler.api:app --host 127.0.0.1 --port 8000
```

GET /health works without configuration. POST sends the instruction to Groq and can incur charges. Keep secrets out of instructions. In a second terminal run

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/api/v1/analyze -Method Post -ContentType application/json -Body '{"instruction":"Write a poem"}' | ConvertTo-Json -Depth 12
```

For an optional paid smoke test, run the following in the configured environment. The file is excluded from normal test discovery by its name.

```powershell
$env:RUN_GROQ_LIVE = '1'
try { python -m pytest -q tests/live_smoke.py } finally { Remove-Item Env:RUN_GROQ_LIVE }
```

## Project map

```text
.env.example   .gitignore   pyproject.toml   README.md
docs/
  architecture.md   pir-specification.md   prompt-design.md
src/promptcompiler/
  __init__.py   api.py   analyzer.py   config.py   pir.py
  prompts/analyzer-v1.txt   prompts/analyzer-v2.txt
  providers/__init__.py   providers/base.py   providers/groq.py
tests/
  test_analysis.py   test_groq.py   live_smoke.py
```

Read the [architecture and failure modes](docs/architecture.md), [PIR field reference](docs/pir-specification.md) and [prompt design](docs/prompt-design.md).

## Historical analyzer-v1 HTTP 200 example

Normal execution now uses analyzer-v2. See [prompt selection and metadata](docs/prompt-design.md) for historical replay options.

Input was `{"instruction":"Write a poem"}`. Uvicorn served this response with FakeProvider. The token counts are fixture values. This example demonstrates serialization and routing only.

```json
{
  "pir": {
    "primary_objective": {"text":"Write a poem","source":"explicit","strength":"mandatory","rationale":null},
    "secondary_objectives": [],
    "instructions": [],
    "task_category": "writing",
    "task_complexity": "simple",
    "input_requirements": [],
    "available_context": [],
    "explicit_constraints": [],
    "inferred_constraints": [],
    "output_requirements": [],
    "success_criteria": [],
    "ambiguities": [],
    "contradictions": [],
    "assumptions": [],
    "verification_requirements": [],
    "required_external_capabilities": [],
    "execution_budget_preferences": [],
    "schema_version": "1.0",
    "original_instruction": "Write a poem"
  },
  "clarification_required": false,
  "questions": [],
  "prompt_version": "analyzer-v1",
  "execution": {
    "provider": "fake",
    "model": "fixture",
    "attempts": 1,
    "usage": {"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}
  }
}
```
