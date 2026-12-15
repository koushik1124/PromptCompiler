# Architecture

FastAPI accepts a single nonblank instruction up to 12,000 characters, preserving whitespace. The limit applies after JSON decoding. Health checks process liveness without contacting a provider. The app factory accepts an injected provider for offline tests. Otherwise configuration is read per analysis request so missing credentials leave health available.

The asynchronous analyzer loads the packaged template, appends the Pydantic Extraction JSON Schema and sends two messages. The provider protocol accepts the messages and schema and returns content, attempts and optional token counts. HTTPX keeps transport dependencies small and enables deterministic transport tests. Each Groq call owns an async client across its retries. There is no task executor, persistent storage or tool invocation.

The analyzer parses the entire completion as strict JSON through Pydantic, adds the original text and schema version locally, validates evidence and derives questions from blockers. It never repairs malformed output with another paid request. Execution metadata stays outside the model-independent PIR. Counts describe the successful response when reported. They may exclude costs from retried requests.

## Configuration and errors

GROQ_API_KEY and GROQ_MODEL are required for analysis. The credential is a SecretStr sent in the authorization header. Application errors omit raw validation input, provider bodies and headers. GROQ_RESPONSE_FORMAT defaults to json_object. Select json_schema for strict structured output on a compatible model or text for prompt-only JSON. See [Groq structured outputs](https://console.groq.com/docs/structured-outputs). There is no automatic downgrade. Model access and schema support depend on the selected model.

GROQ_TIMEOUT_SECONDS defaults to 30 per attempt and must be positive and at most 120. GROQ_RETRIES defaults to 1 and accepts 0 through 3. Timeouts, transport failures and HTTP 408, 429, 500, 502, 503 and 504 retry with delays starting at 250 ms and doubling. Other rejections and invalid outputs fail immediately.

| HTTP | Meaning |
| --- | --- |
| 422 | Invalid request shape or instruction |
| 502 | Rejected provider request, invalid envelope or invalid extraction |
| 503 | Missing or invalid configuration, exhausted transport or transient status retries |
| 504 | Final attempt timed out locally |

This local prototype has no authentication, rate limiting or raw request byte cap. Keep it on loopback. The service sends user text to the selected provider and returns it in the PIR. Generated text remains untrusted. Mocked results test the protocol and validation rules. They cannot measure model comprehension or adversarial robustness.
