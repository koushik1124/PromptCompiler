# Prototype Security Boundaries (Milestone 4)

Milestone 4 prepares the API and compiler runtime for controlled prototype deployment without implementing full multi-tenant authentication or a database.

## Implemented Controls

- **Input & Context Bounds (`ServerSecurityLimits`)**:
  - `max_instruction_chars = 12000`, `max_context_items = 20`, `max_context_total_chars = 24000`, `max_supplied_examples = 10`.
- **Server-Enforced Ceilings**:
  - `max_provider_attempts_ceiling = 25`, `max_execution_stages_ceiling = 12`, `max_deadline_seconds_ceiling = 120.0`.
  - Requests attempting to exceed server ceilings raise `SecurityPolicyError` (HTTP `400`).
- **Concurrency & Timeouts**:
  - `asyncio.Semaphore(max_concurrent_executions)` (default `4`, configurable via `MAX_CONCURRENT_EXECUTIONS`) bounds active concurrent pipelines.
  - Per-call timeouts and overall `deadline_seconds` are enforced inside `ExecutionContext`.
- **Model & Provider Allowlisting**:
  - Clients cannot pass arbitrary `provider_url` fields (`extra="forbid"`, provider URL fixed in `GroqProvider`) or unallowed models when `ALLOWED_GROQ_MODELS` / `allowed_models` is configured.
- **Server-Side Credentials & Redaction**:
  - API keys are loaded strictly server-side from `.env` / OS environment (`SecretStr`).
  - `sanitize_text()` redacts `Bearer ...`, `gsk_...`, and `api_key=...` patterns from error messages and trace records.
- **Explicit CORS**:
  - Disabled by default; enabled only for explicit comma-separated origins via `CORS_ALLOWED_ORIGINS` (never wildcard credentials).
- **Untrusted Data Separation & Protected Envelopes**:
  - User instructions, supplied context, supplied examples, and intermediate artifacts are JSON-encoded inside `<untrusted ...>` XML delimiters, and Meta-Prompting outputs are checked for override injections and mandatory constraint retention.

## Remaining Public Deployment Requirements (Out of Scope for M4)

- Per-user / per-IP authentication and rate limiting (reverse proxy or API gateway).
- Persistent audit logging and abuse monitoring in an external database.
- Multi-worker shared distributed semaphore / quota store (in-process `asyncio.Semaphore` applies per worker process only).
