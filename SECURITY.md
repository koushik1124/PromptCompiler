# Security policy

## Responsible disclosure

Use GitHub private vulnerability reporting if the owner has enabled it. Otherwise ask the maintainer for a private reporting channel using the profile linked in the README. Send a minimal synthetic reproduction, commit ID, expected outcome and sanitized request ID. Keep keys, user inputs, model output and exploit details out of public issues. The current application is a portfolio prototype with no supported older release branches.

## Anonymous access matrix

Production requires `APP_ENV=production`. The server registers only these product routes. GET endpoints are free metadata. Explicit browser origins can also use CORS preflight. CORS grants browser access and provides no identity guarantee.

| Route | Audience and operation | Provider | Default bound | Production authority |
|---|---|---|---|---|
| GET /health | Anyone, check startup | None | Static response | Available after config and packaged resources load |
| GET /api/v1/techniques | Anyone, read registry | None | Nine definitions | Read only |
| POST /api/v1/engineer | Anyone, Instant | None | 30/min/peer | Fixed local analysis |
| POST /api/v1/engineer | Anyone, Smart | Up to 2 | 3/min/peer | Server model or disclosed fallback |
| POST /api/v1/run | Anyone, Run | Up to 8 execution calls | 2/min/peer | Validated technique, no custom graph |
| POST /api/v1/run with include_baseline | Anyone, Compare | Up to 8 plus 1 baseline | 1/min/peer | Same policy, independent baseline |
| POST /api/v1/analyze | Local PIR analysis | Yes | Local configuration | Absent |
| POST /api/v1/route | Local routing | None | Local configuration | Absent |
| POST /api/v1/compile | Local compilation | No execution | Local configuration | Absent |
| POST /api/v1/execute | Local compiled execution | Yes | Runtime limits | Absent |
| POST /api/v1/execute/stream | Local streamed execution | Yes | Runtime limits | Absent |
| GET /docs, /docs/oauth2-redirect, /redoc, /openapi.json | Local reference | None | Documentation | Absent |

Do not expose the development app. Diagnostics and experiment runners remain local CLI operations. There is no public file, administrative, retrieval or shell interface.

## Enforcement

- Production accepts only the configured model. Edited prompts remain untrusted text. The server reparses the request, ignores client intent for execution gates and computes local intent from original input. An explicit technique must be registered. The only allowed pairs are Plan-and-Solve or Dynamic Few-Shot followed by Contrastive. No client-supplied graphs, capability grants, costs or status overrides.
- Up to 65,536 request bytes, 5,000 prompt characters, 32 context entries totaling 10,000 characters, four examples totaling 10,000 serialized characters and 16,000 engineered characters. Typed Pydantic contracts limit nesting and reject unknown fields. Output allowances are 64–1,024 tokens per generation. Smart analysis uses 768 and construction uses 1,024.
- One active provider-backed request per transport peer, two globally by default. The server ignores forwarded headers under the supplied Uvicorn configuration. Reverse proxies can pool visitors under one address or distribute them across peers. Do not trust arbitrary forwarding chains. Establish the ingress proxy boundary before enabling any forwarded IP processing. No user identity or distributed abuse prevention is implied.
- The single event loop reserves worst-case attempts before work. Each provider dispatch consumes one slot even on failure, cancellation or absent usage. Unused reservations return on exit. Retries are disabled in production. Run without a supplied engineered prompt can also request Smart analysis and construction, adding up to two attempts. Absolute request ceilings are thus 10 for Run and 11 for Compare. The dashboard passes the existing prompt. Technique limits include four subproblems, three candidates, two revisions and four verification questions. The overall deadline is 120 seconds. A timeout or cancellation cannot undo a request already sent.
- Shared rolling allowance defaults to 60 dispatches/hour. Admission can reject work even if a shorter execution would fit. HTTP 429 includes Retry-After. In-memory counters reset on restart and are independent across workers or replicas. They cannot guarantee daily spending or monetary limits. Keep a single worker and configure independent provider-side limits before wider exposure. GET requests, invalid bodies and connection floods need upstream protection.
- Reported tokens are distinct from estimates. Unknown usage remains missing and still costs an attempt. JSON logs on the execution routes include request ID, path, status, duration, usage where available and failure category. Dynamic subproblem IDs are excluded. Do not enable debug logging, HTTP body dumps or query-string access logs.

## Data handling

Credentials belong in server secrets only. Keep environment files, private keys, raw captures, new experiment runs and logs outside Git. Review historical artifacts before publication. Secure or remove browser history on shared devices. User text and context can reach the provider during Smart, Run and Compare. The app does not store public requests in a server database. The frontend uses local storage, external Google Fonts and untrusted Markdown with KaTeX trust disabled. Treat generated links and exported files as untrusted. Server-side metering does not establish factual correctness or defend against every prompt injection.
