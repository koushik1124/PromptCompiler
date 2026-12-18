"""Single-worker admission control for the four anonymous production routes."""

import asyncio
import inspect
import json
import logging
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

from .config import Settings
from .engine.templates import (
    load_contrastive_library,
    load_example_library,
    load_technique_template,
)
from .engineer import (
    EngineerRequest,
    RunRequest,
    RunResponse,
    engineer_prompt,
    execute_engineered_run,
)
from .providers.base import (
    Completion,
    GenerationOptions,
    InvalidRequestError,
    Provider,
    ProviderError,
    is_length_truncation,
)
from .providers.groq import GroqProvider
from .routing.registry import TechniqueId

log = logging.getLogger("uvicorn.error")
Body = EngineerRequest | RunRequest


def reject(seconds: int = 60) -> None:
    raise HTTPException(
        429,
        "Public usage limit reached. Wait before trying again.",
        headers={"Retry-After": str(seconds)},
    )


def bounded(
    env: dict[str, str], key: str, maximum: int, default: int | None = None
) -> int:
    value = int(env.get(key, str(maximum if default is None else default)))
    if not 1 <= value <= maximum:
        raise ValueError(f"Invalid {key}")
    return value


class Limits:
    def __init__(self, env: dict[str, str]) -> None:
        self.rates = {
            k: bounded(env, k + "_RPM", v)
            for k, v in {"INSTANT": 30, "SMART": 3, "RUN": 2, "COMPARE": 1}.items()
        }
        self.hour = bounded(env, "PROVIDER_ATTEMPTS_PER_HOUR", 1000, 60)
        self.concurrent = bounded(env, "MAX_CONCURRENT_EXECUTIONS", 4, 2)
        self.size = bounded(env, "MAX_REQUEST_BYTES", 65536)
        self.attempts = bounded(env, "MAX_PROVIDER_ATTEMPTS", 8)
        self.timeout = bounded(env, "EXECUTION_TIMEOUT_SECONDS", 120)
        self.origins = tuple(
            s.strip()
            for s in env.get("CORS_ALLOWED_ORIGINS", "").split(",")
            if s.strip()
        )
        if any(
            not re.fullmatch(r"https://[A-Za-z0-9.-]+\.[A-Za-z]{2,}", s)
            for s in self.origins
        ):
            raise ValueError("Production requires explicit HTTPS origins")
        self.active: set[str] = set()
        self.windows: dict[tuple[str, str], deque[float]] = {}
        self.used: deque[float] = deque()
        self.reserved = 0

    def admit(self, client: str, kind: str, reserve: int) -> None:
        # No suspension between checks and reservation on the single event loop.
        now = time.monotonic()
        key = (client, kind)
        if len(self.windows) >= 4096:
            self.windows = {k: v for k, v in self.windows.items() if v[-1] > now - 60}
            if key not in self.windows and len(self.windows) >= 4096:
                reject()
        window = self.windows.setdefault(key, deque())
        while window and window[0] <= now - 60:
            window.popleft()
        if len(window) >= self.rates[kind]:
            reject(int(60 - now + window[0]) + 1)
        window.append(now)
        if not reserve:
            return
        while self.used and self.used[0] <= now - 3600:
            self.used.popleft()
        if client in self.active or len(self.active) >= self.concurrent:
            reject(2)
        if len(self.used) + self.reserved + reserve > self.hour:
            reject(int(3600 - now + self.used[0]) + 1 if self.used else 60)
        self.reserved += reserve
        self.active.add(client)


@dataclass
class Meter:
    delegate: Provider
    limits: Limits
    remaining: int
    audit: dict[str, Any]
    tokens: int = 0
    missing: int = 0
    attempts: int = 0

    @property
    def model(self) -> str:
        return self.delegate.model

    @property
    def name(self) -> str:
        return self.delegate.name

    async def complete(
        self,
        system: str,
        user: str,
        schema: dict[str, object],
        *,
        options: GenerationOptions | None = None,
    ) -> Completion:
        if self.remaining <= 0:
            reject()
        self.remaining -= 1
        self.limits.reserved -= 1
        self.limits.used.append(time.monotonic())
        self.attempts += 1
        self.missing += 1
        try:
            accepts_options = (
                "options" in inspect.signature(self.delegate.complete).parameters
            )
            if accepts_options:
                result = await self.delegate.complete(
                    system,
                    user,
                    schema,
                    options=options,  # type: ignore[call-arg]
                )
            else:
                result = await self.delegate.complete(system, user, schema)
        except ProviderError as exc:
            self.audit["provider_error"] = exc.category
            self.audit["provider_http"] = exc.status_code
            entry: dict[str, Any] = {
                "category": exc.category,
                "error_type": type(exc).__name__,
                "http_status": exc.status_code,
                "attempts": exc.attempts,
            }
            if exc.provider_error_code:
                entry["provider_code"] = exc.provider_error_code
            if exc.retry_after_seconds is not None:
                entry["retry_after_seconds"] = exc.retry_after_seconds
            if exc.rate_limit_headers:
                entry["rate_limit_headers"] = dict(exc.rate_limit_headers)
            if isinstance(exc, InvalidRequestError) and exc.local_diagnostic:
                entry["diagnostic"] = exc.local_diagnostic
            if options is not None:
                if options.response_format is not None:
                    entry["response_format"] = options.response_format
                if options.max_output_tokens is not None:
                    entry["max_completion_tokens"] = options.max_output_tokens
            self.audit.setdefault("provider_failures", []).append(entry)
            # Do not propagate a provider's arbitrary diagnostic text.
            exc.args = ("Provider rejected or could not complete this request.",)
            raise
        if is_length_truncation(result.finish_reason):
            self.audit["finish_reason"] = result.finish_reason
        u = result.usage
        if u is None:
            return result
        total = u.total_tokens
        if (
            total is None
            and u.prompt_tokens is not None
            and u.completion_tokens is not None
        ):
            total = u.prompt_tokens + u.completion_tokens
        if total is not None:
            self.tokens += total
            self.missing -= 1
        return result


async def read_body(request: Request, limits: Limits, model: str) -> Body:
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > limits.size:
            raise HTTPException(413, "Request too large.")
        raw.extend(chunk)
    try:
        body: Body
        if request.url.path.endswith("/run"):
            body = RunRequest.model_validate_json(raw)
        else:
            body = EngineerRequest.model_validate_json(raw)
    except ValidationError:
        raise HTTPException(
            422, "Check the request fields and enter a non-empty prompt."
        ) from None
    if body.model not in (None, model):
        raise HTTPException(400, "Use the server default model.")
    if (
        len(body.prompt) > 5000
        or len(body.context) > 32
        or sum(map(len, body.context)) > 10000
    ):
        raise HTTPException(
            413,
            "Use up to 5000 prompt and 10000 context characters in at most 32 entries.",
        )
    if (
        len(body.supplied_examples) > 4
        or sum(len(e.model_dump_json()) for e in body.supplied_examples) > 10000
    ):
        raise HTTPException(413, "Too many or oversized examples.")
    if isinstance(body, RunRequest):
        choices = body.selected_techniques
        if body.engineered_prompt is not None and (
            not body.engineered_prompt.strip() or len(body.engineered_prompt) > 16000
        ):
            raise HTTPException(
                422, "Check engineered prompt length (1–16000 characters)."
            )
        if (
            body.max_provider_attempts > limits.attempts
            and "max_provider_attempts" in body.model_fields_set
        ):
            raise HTTPException(422, "Requested attempt limit exceeds server policy.")
        if not 64 <= (body.max_output_tokens or 1024) <= 1024:
            raise HTTPException(422, "Use 64–1024 output tokens.")
        # Client intent is presentation data. Recompute local execution gates.
        body = body.model_copy(
            update={
                "detected_intent": None,
                "max_provider_attempts": min(
                    body.max_provider_attempts, limits.attempts
                ),
            }
        )
    else:
        choices = body.preferred_techniques
    if len(choices) > 1 and choices not in (
        (TechniqueId.PLAN_AND_SOLVE, TechniqueId.CONTRASTIVE_PROMPTING),
        (TechniqueId.DYNAMIC_FEW_SHOT, TechniqueId.CONTRASTIVE_PROMPTING),
    ):
        raise HTTPException(422, "Unsupported technique combination.")
    return body


def public_result(result: RunResponse, audit: dict[str, Any]) -> RunResponse:
    if (
        result.execution_status == "completed"
        and result.validation
        and not result.validation.passed
    ):
        result = result.model_copy(update={"execution_status": "validation_failed"})
    audit["execution_status"] = result.execution_status

    def message(status: str) -> str | None:
        if status == "completed":
            return None
        return {
            "clarification_required": "Provide the missing inputs before running.",
            "rate_limited": "Provider rate limit reached. Wait before retrying.",
            "budget_exhausted": "Execution budget exhausted. Simplify the task.",
            "authentication_failed": "Provider credentials unavailable. Use Instant mode.",
            "model_unavailable": "The configured model is unavailable.",
            "unsupported_capability": "Required capability unavailable.",
            "validation_failed": "Output failed validation. Check the response against your requirements.",
            "provider_failed": "Provider could not complete the request. Try Instant mode or retry later.",
            "provider_timeout": "Provider request timed out. Shorten the task or retry later.",
            "output_truncated": "Output truncated. Request a shorter answer.",
        }.get(status, "Execution incomplete. Check the input or try again later.")

    updates: dict[str, Any] = {"error": message(result.execution_status)}
    if result.execution_status == "validation_failed" and result.validation:
        audit["last_stage"] = "final_validation"
    elif result.error and result.executed_stages:
        stage = result.executed_stages[-1]
        for prefix in ("ltm_solve_", "cove_answer_"):
            if stage.startswith(prefix):
                stage = prefix.rstrip("_")
        audit["last_stage"] = stage
    if result.baseline_comparison:
        base = result.baseline_comparison
        audit["baseline_status"] = base.execution_status
        if base.error and base.executed_stages:
            audit["baseline_stage"] = base.executed_stages[-1]
        if base.error:
            updates["baseline_comparison"] = base.model_copy(
                update={"error": message(base.execution_status)}
            )
    return result.model_copy(update=updates)


def register_public(
    api: FastAPI, env: dict[str, str], provider: Provider | None
) -> tuple[str, ...]:
    limits = Limits(env)
    for technique in TechniqueId:
        load_technique_template(technique)
    load_example_library()
    load_contrastive_library()
    settings = Settings.environment()
    if (
        settings.retries
        or settings.timeout > 30
        or settings.response_format != "json_object"
    ):
        raise ValueError("Use GROQ_RETRIES=0, timeout <=30 and json_object")
    if settings.allowed_models and settings.model not in settings.allowed_models:
        raise ValueError("Configured model is not allowed")
    secret = settings.api_key.get_secret_value()
    if secret and (
        not secret.isascii()
        or not secret.isprintable()
        or " " in secret
        or secret in settings.model
    ):
        raise ValueError("Invalid server credential configuration")
    backend = provider or (GroqProvider(settings) if secret.strip() else None)

    async def process(
        body: Body, meter: Meter | None, audit: dict[str, Any]
    ) -> dict[str, Any]:
        if isinstance(body, EngineerRequest):
            engineered = await engineer_prompt(body, provider=meter)
            audit["execution_status"] = engineered.analysis_source
            return engineered.model_dump(mode="json")
        assert meter is not None
        result = await execute_engineered_run(body, meter)
        return public_result(result, audit).model_dump(mode="json")

    @api.post("/api/v1/engineer")
    @api.post("/api/v1/run")
    async def dispatch(request: Request) -> JSONResponse:
        start = time.monotonic()
        client = request.client.host if request.client else "shared"
        audit: dict[str, Any] = {
            "request_id": uuid.uuid4().hex,
            "endpoint": request.url.path,
        }
        response = JSONResponse({"detail": "Cancelled."}, 499)
        meter = None
        try:
            async with asyncio.timeout(limits.timeout):
                body = await read_body(request, limits, settings.model)
                if isinstance(body, RunRequest):
                    kind = "COMPARE" if body.include_baseline else "RUN"
                    extra = (
                        2
                        if body.use_llm_analysis and body.engineered_prompt is None
                        else 0
                    )
                    reserve = (
                        body.max_provider_attempts + extra + int(body.include_baseline)
                    )
                    if not backend:
                        raise HTTPException(
                            503, "Provider unavailable. Use Instant mode."
                        )
                else:
                    kind = "SMART" if body.use_llm_analysis else "INSTANT"
                    reserve = 2 if body.use_llm_analysis and backend else 0
                limits.admit(client, kind, reserve)
                if reserve and backend:
                    meter = Meter(backend, limits, reserve, audit)
                if meter:
                    # The request body has been consumed. Stop later stages on disconnect.
                    worker = asyncio.create_task(process(body, meter, audit))
                    disconnect = asyncio.ensure_future(request.receive())
                    try:
                        await asyncio.wait(
                            (worker, disconnect), return_when=asyncio.FIRST_COMPLETED
                        )
                        if not worker.done():
                            raise ClientDisconnect()
                        data = worker.result()
                    finally:
                        worker.cancel()
                        disconnect.cancel()
                        await asyncio.gather(worker, disconnect, return_exceptions=True)
                else:
                    data = await process(body, None, audit)
                response = JSONResponse(data)
                if secret and secret.encode() in response.body:
                    raise HTTPException(502, "Invalid provider response.")
        except HTTPException as exc:
            response = JSONResponse(
                {"detail": exc.detail}, exc.status_code, headers=exc.headers
            )
        except TimeoutError:
            response = JSONResponse(
                {"detail": "Execution timed out. Shorten the task."}, 504
            )
        except ClientDisconnect:
            response = JSONResponse({"detail": "Disconnected."}, 499)
        except ValidationError:
            response = JSONResponse(
                {"detail": "Input or generated data failed validation."}, 422
            )
        except Exception as exc:  # noqa: BLE001 - prevent untrusted exception text reaching ASGI logs
            audit["failure"] = type(exc).__name__
            response = JSONResponse({"detail": "Unexpected execution failure."}, 500)
        finally:
            if meter:
                limits.reserved -= meter.remaining
                limits.active.discard(client)
                audit.update(
                    attempts=meter.attempts,
                    reported_tokens=meter.tokens,
                    missing_usage=meter.missing,
                )
            audit.update(
                status=response.status_code,
                duration_ms=round((time.monotonic() - start) * 1000),
            )
            has_failure = (
                response.status_code >= 400
                or "provider_error" in audit
                or "provider_failures" in audit
                or audit.get("execution_status")
                not in (None, "completed", "deterministic", "llm_analyzer")
                or audit.get("baseline_status") not in (None, "completed")
            )
            if has_failure:
                log.warning(json.dumps(audit))
            else:
                log.info(json.dumps(audit))
        response.headers["X-Request-ID"] = audit["request_id"]
        response.headers["Cache-Control"] = "no-store"
        return response

    return limits.origins
