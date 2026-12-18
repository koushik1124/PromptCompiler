# Troubleshooting and rollback

Start with the service, release SHA, UTC time, HTTP status and X-Request-ID. Separate API status from each execution status. Keep only sanitized events. Avoid request bodies, headers, model text, screenshots with user data or environment dumps.

| Symptom | Check and action | Confirm recovery |
|---|---|---|
| Render fails to start or times out | Review build and startup events. Use the repository root, Python 3.11.15 and the exact [Uvicorn command](deployment.md) with `$PORT`. Remove reload and extra workers. | GET /health returns 200 |
| Module missing | Inspect installed runtime dependencies. Rebuild with `pip install .` from a clean environment. | Import promptcompiler.api outside the checkout |
| Missing template or example library | Inspect wheel entries for both analyzer files, nine technique JSON files and two libraries. Fix package data and rebuild. | Startup and /api/v1/techniques succeed |
| Environment validation failure | Compare variable names and nonsecret policy values with [the reference](deployment.md). Set production mode and zero retries. | Ready process and no /docs |
| Vercel build fails | Check frontend root, Node 24, lockfile and first failing CI command. Use a clean workspace if Windows holds native modules. | Reproduce npm ci and build, then load assets |
| Dashboard gets HTML or wrong endpoint | Check the compiled VITE_API_BASE_URL and Network tab. Correct the production variable and rebuild. | Smoke script sees correct backend and asset types |
| CORS failure | Check Origin, preflight method and content type. Add the exact HTTPS frontend origin in Render and restart. | Browser and OPTIONS succeed |
| Cold start or unavailable backend | Check Render readiness and connection separately. Keep the draft. Wait for health before submitting again. | Instant succeeds once |
| 401 or 403 | Check presence, scope and service assignment of the server key privately. Restore authorized configuration with owner approval. | Health and Instant, then one approved Smart request |
| Model unavailable or request rejected | Confirm configured model and stage format. Review sanitized category and stage. Do not silently switch models. | Reproduce with mocks and verify a separately approved request |
| Provider 429 or service 5xx | Check provider status and quota. Pause provider operations. Do not retry billable stages automatically. | Check allowance, then one approved probe |
| App 429, concurrency or budget exhausted | Inspect Retry-After, active requests, proxy pooling and remaining hourly headroom. Wait or simplify the task. | Next eligible request admitted, limits still enforced |
| Timeout, interruption or partial comparison | Check each side, missing usage and attempted stages. Preserve successful output. An interrupted upstream attempt may still be billed. | Confirm no replay and slots released |
| Invalid JSON, truncation or rejected artifact | Inspect failure category and affected stage. Recreate with synthetic responses. Check schema and output format. | Regression passes, failed outputs remain labeled |
| Frontend/backend mismatch | Compare both SHAs and API response shape. Restore compatible versions. | Smoke checks and UI tests pass |
| Markdown or equations broken | Check CSS and KaTeX font URLs for 404s, cached assets and code delimiters. Rebuild from lockfile. | Test inline math, prices and long equations on mobile |
| Storage unavailable | Copy or export the draft. Check privacy mode and available storage. Never clear user history without permission. | Save and reopen synthetic content |
| Unexpected 500 | Correlate request ID with deployment and sanitized exception class. Reproduce locally using fixtures. Keep debug disabled. | Regression and smoke checks pass |

## Restrict and recover

1. Identify the affected release and last verified compatible frontend/backend pair. Preserve sanitized evidence and mark the incident open.
2. With operator authorization, remove the server key from the service environment and restart to disable inference while preserving Instant. Smart should report deterministic fallback and Run should return 503. A lower hourly cap can instead restrict usage. Restarts reset counters.
3. With approval, restore the last known good deployment of the affected service in its platform dashboard. Restore the matching counterpart if contracts changed. Recheck CORS, runtime, model, key assignment, build-time API origin and worker count. Rollbacks may leave environment changes in place.
4. Run the [zero-cost smoke procedure](deployment.md), verify browser behavior and review error rates. Restore provider access only with approval. Verify one bounded live operation separately if needed. Record the deployed IDs, result and remaining risk before closing.

Do not rewrite Git history, rotate secrets, change accounts or roll back services automatically.
