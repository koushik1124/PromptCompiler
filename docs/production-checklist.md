# Local release review · 18 December 2026

Scope is the anonymous single-worker portfolio deployment. Baseline `6a764fe` captures the reviewed dashboard, existing API changes and tests on top of `3faa94f`. No origin, release URL or public deployment was created. The intended branch is `master`.

## Verification record

| Check | Original | Release candidate |
|---|---|---|
| `ruff check .` | exit 0 | exit 0 |
| `ruff format --check .` | exit 0, 102 files | exit 0, 104 files |
| `mypy --strict src tests` | exit 0, 67 files | exit 0, 69 files |
| `python -m pytest -q` | exit 0, 230 passed | exit 0, 240 passed |
| `npm ci` | exit 0 isolated | exit 0 isolated |
| `npm run typecheck` | exit 0 | exit 0 |
| `npm run test -- --no-file-parallelism` | exit 0, 4 passed | exit 0, 8 passed |
| `npm run build` | exit 0 | exit 0, 856.62 kB JS (254.67 kB gzip) |

Checks ran on Windows with Python 3.11.15 and Node 24. Pytest used `--basetemp ".pytest_cache/release-$([guid]::NewGuid())"` for a writable isolated temp directory. An initial in-place npm ci hit a Windows native module lock. Installed local dependencies were restored with `npm install --no-save --no-audit --no-fund --prefer-offline`. Fresh copies used `npm ci --no-audit --no-fund`, with `--offline` for the final cached run, and `VITE_API_BASE_URL=https://example.org` as an inert build-time origin. One initial parallel baseline run exceeded a 15-second UI test limit. Serial reruns kept the timeout and assertions unchanged. The final unmodified `npm run test` command also passed all eight tests in the workspace (exit 0). No live Groq traffic.

A clean empty runtime was created with `uv venv --python 3.11` and installed non-editably with `uv pip install --python PATH_TO_ENV_PYTHON .` after the offline cache lacked python-dotenv. `uv build --wheel` and `uv pip install --reinstall-package promptcompiler` on that wheel succeeded. The zip inventory matched all 13 resources. Outside the checkout, with an empty key and PYTHONPATH, Uvicorn served loopback health, nine techniques and Instant with zero calls. Docs and graph execution returned 404. Graceful shutdown succeeded. The Render CLI command and pip build are configured for Linux. Hosted execution and macOS setup remain unverified.

## Findings and corrections

| Severity | Finding and disposition | Evidence |
|---|---|---|
| Release blocker, corrected | `api.create_app` exposed local research endpoints and accepted unrestricted model overrides when the allowlist was empty. Production now mounts only product operations and pins the configured model. | tests/test_public.py routes, CORS and invalid model |
| Release blocker, corrected | Product execution accepted caller intent and high bounds without shared admission. `public.read_body`, `Limits.admit` and `Meter.complete` validate, recompute gates, reserve across peers, time out and release. | Scope, rejection, expiry, timeout, cancellation and partial results tests |
| Important, corrected | `engineer_prompt` formatted exception details into fallback logs. Exceptions now expose the type and a redaction marker. Public provider errors are summarized. | Redaction and failure fixtures |
| Important, corrected | `execute_engineered_run` included baseline time in the engineered timer and forced object mode on explicit arrays. `public_result` labels invalid answers while retaining the response. | Controlled clock and mocked Groq transport |
| Important, corrected | `requestJson` trusted casts on successful HTTP responses. The UI now checks the main contract fields and handles cold starts, timeout and throttling. | Production.test.ts and App.test.tsx |
| Important, corrected | Silent storage failures and stale outputs could hide saved work. History validates entries, reports quota issues, preserves existing bookmarks on failed writes and clears stale results after edits. | Storage tests and dashboard interaction suite |
| Minor, corrected | Blocked clipboard writes failed silently. A manual-copy notice and source-preserving Markdown download remain available. | Export.test.tsx |
| Informational | Vite warns about a large main bundle. KaTeX and Markdown are used on the main workspace. No unmeasured split was introduced. TestClient reports a Starlette deprecation. npm reports esbuild install-script policy. KaTeX reports the intentionally blocked HTML command in its safety test. | Local build and test output |

## Sanity checks and limitations

- Verified synthetic Smart and Run/Compare workflows, empty editor, mode switching, editing, copying, context, clarification, history, settings, theme and math through component tests. Browser checks used mocked service metadata. Desktop 1366×768 and mobile 390×844 and 360×740 showed no page overflow or uncaught startup errors. The screenshot uses local fallback fonts. Hosted fonts, native download permissions, actual mobile hardware and all browser engines remain unverified.
- Startup never resubmits a previous operation. Refresh can lose an unsaved draft or an in-flight answer. A browser cancellation cannot guarantee an upstream refund. Local history is subject to browser storage policy. No unattended billable replay.
- Secret review checked the configured credential and common credential/private-key patterns in Git objects, active files, experiments, fixtures and diagnostics without printing secrets. The three flagged historical versions of `tests/test_experiments.py` contain a synthetic test string. No known credential rotation finding. Pattern matching is not proof of absence. Previously tracked research evidence was preserved.
- YAML parsed locally. Hosted CI, actual cloud routing, production TLS/CORS, cold starts, live Groq model availability, provider quota and rollbacks remain unverified. No license was assigned. The supplied LinkedIn link could not be independently verified.

- The release build scan covered 62 files, plus 38 historical results, two ignored diagnostic captures and two regression fixtures. No configured-key or tested private-key patterns matched. The smoke script passed in memory against the real built assets and installed application over mocked HTTP transport. No public TLS or external service was tested.
- During setup an early local static server briefly started from the repository root on loopback before its build directory was ready. It was stopped, no requests appeared in its output, and the port was verified closed. The successful check used only the isolated distribution directory.

## Release gates

1. Confirm repository ownership, visibility, license decision and readiness to publish historical research. Inspect `git status --short` and the release commit.
2. Follow [deployment](deployment.md), including the hosted CI check and explicit production mode. Keep the provider disabled until proxy pooling, quotas and monitoring are acceptable.
3. Run the zero-cost smoke checks against actual origins and review browser console, network, storage, refresh, mobile scrolling and copy/export. Test one approved billable sequence separately.
4. Follow [recovery](troubleshooting.md) on any failure. Do not advertise a public demo until end-to-end deployment has been verified.
