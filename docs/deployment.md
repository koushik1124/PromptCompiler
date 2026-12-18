# Publishing PromptCompiler

## Local release

Review [the checklist](production-checklist.md) and [access policy](../SECURITY.md). This repository currently uses `master`. These commands assume a new empty remote under the author's GitHub account, no existing origin, and the reviewed release committed locally. Confirm ownership and availability of the proposed name first. No remote has been created or verified.

```powershell
git status --short
git log -2 --oneline
git remote -v
git remote add origin https://github.com/koushik1124/PromptCompiler.git
git push -u origin master
```

Do not force-push. Use the existing origin if it is already correct. Check the hosted workflow before deployment. It has read-only repository permissions, no inference secrets and no deploy steps. Action references follow the official [checkout](https://github.com/actions/checkout), [Python](https://github.com/actions/setup-python) and [Node](https://github.com/actions/setup-node) releases.

## Render

1. Use a Blueprint from the repository root [render.yaml](../render.yaml) or create one Python web service from the approved branch. Select Free if available. Stop if the platform requires paid changes. Use no root-directory override, no reload, one worker, manual releases and health path `/health`.
2. Build with `pip install .`. Start with the exact shell command below. Keep the literal `$PORT` so Render injects its port.
3. Set production variables from the table. Supply secrets privately via Render. Leave the key absent for Instant-only operation. If the Blueprint form requires a value, use the manual service setup for this stage. Start with CORS blank until the real frontend origin is known. Never paste secret values into YAML.
4. Check startup, GET `/health` and GET `/api/v1/techniques`. A ready process has validated its configuration, loaded nine templates and both curated libraries and registered public routes. Health does not probe Groq. Record the HTTPS origin and release SHA.

```sh
python -m uvicorn promptcompiler.api:app --host 0.0.0.0 --port $PORT --workers 1 --no-proxy-headers --no-access-log --log-level info
```

Reference [FastAPI on Render](https://render.com/docs/deploy-fastapi), [Python versions](https://render.com/docs/python-version), [Blueprint fields](https://render.com/docs/blueprint-spec) and [Uvicorn settings](https://www.uvicorn.org/settings/).

## Vercel

1. Import the same approved commit. Set the production branch to the published branch. Select `frontend` as Root Directory and Vite as framework. Use Node 24, `npm ci`, `npm run build` and output `dist`. The workspace uses client state with a single entry page. No routing rewrite or vercel.json is required.
2. In Production set `VITE_API_BASE_URL` to the Render HTTPS origin only. Avoid a trailing path, credentials or query string. The value is public and fixed at build time. Rebuild after changing it. Do not set a Groq secret here.
3. Set Render `CORS_ALLOWED_ORIGINS` to the exact stable Vercel HTTPS origin without a trailing slash. Redeploy the backend. Use separate explicit origins for any approved previews. Do not authorize wildcard preview domains. Repeat smoke checks.
4. Record both deployment IDs and their compatible Git SHA. A public link belongs in the README only after verification.

Reference [Vercel Vite integration](https://vercel.com/docs/frameworks/frontend/vite) and [build configuration](https://vercel.com/docs/builds/configure-a-build).

## Environment reference

The root [server example](../.env.example) is for development. The [frontend example](../frontend/.env.example) points at a local backend. Leave frontend configuration unset during local development to use Vite's proxy. OS variables override .env.

| Server setting | Production value or default |
|---|---|
| APP_ENV | `production`. Local default `development` enables experimental routes. Render startup rejects development mode. |
| PYTHON_VERSION | Render runtime `3.11.15` |
| GROQ_API_KEY | Server secret. An absent key disables Run and makes Smart fall back locally. |
| GROQ_MODEL | `qwen/qwen3.8-27b` |
| ALLOWED_GROQ_MODELS | Optional comma-separated local allowlist. In production the configured model must be included when set. Public overrides are restricted to the configured model. |
| GROQ_TIMEOUT_SECONDS, GROQ_RETRIES, GROQ_RESPONSE_FORMAT | `30`, `0`, `json_object`. Production rejects retries, larger timeouts and other global formats. Stage overrides still apply. |
| GROQ_TEMPERATURE, GROQ_TOP_P, GROQ_MAX_OUTPUT_TOKENS | Optional fallback defaults. Leave blank. Explicit stage settings take precedence. |
| CORS_ALLOWED_ORIGINS | Comma-separated explicit HTTPS origins. Blank gives no production cross-origin access. |
| INSTANT_RPM, SMART_RPM, RUN_RPM, COMPARE_RPM | Per-peer rolling minute ceilings 30, 3, 2, 1. Can be lowered. |
| MAX_CONCURRENT_EXECUTIONS | 2 active provider workflows globally, adjustable from 1 to 4. One per peer. |
| MAX_REQUEST_BYTES, MAX_PROVIDER_ATTEMPTS, EXECUTION_TIMEOUT_SECONDS | Up to 65536 bytes, 8 downstream attempts, 120 seconds. Engineering and comparison reserves are separate. |
| PROVIDER_ATTEMPTS_PER_HOUR | 60 by default, range 1–1000. Allow enough headroom for full reservations. |
| Logging | Uvicorn CLI `--log-level info --no-access-log`. Read JSON events from the service logs. |

## Verification after deployment

Replace the two origins with verified service addresses. Run from a local Python environment containing HTTPX.

```sh
python scripts/smoke.py https://FRONTEND_HOST https://BACKEND_HOST
```

This checks TLS, assets, compiled API URL, readiness, preflight, rejected blank input and one Instant call. It sends zero paid requests. In a clean browser open DevTools, select Instant, translate a short sentence, inspect the actual POST and ensure zero engineering calls. Refresh and confirm that no billable call replays. Check Copy, Export, saved history, theme, console and horizontal scrolling at 1366×768 and 390×844. Confirm an unlisted origin cannot read a response. A startup delay may precede readiness on a free instance.

### Optional paid check

**At most 19 provider attempts** for one dashboard Smart operation (2), one downstream Run (8) and one Compare (8 plus one baseline). Use a short synthetic prompt. Check available limits before starting. Wait between operations if throttled. Reuse the existing engineered prompt and keep retries disabled. Confirm Smart source, usage, no repeated engineering in Run, comparison statuses, baseline call count and timing. Stop on the first unexpected failure. Capture only request IDs and sanitized metrics. Do not invoke research runners.
