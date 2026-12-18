import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import suppress

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from .analyzer import Analysis, analyze
from .compiler import (
    CompileRequest,
    CompileResponse,
    ExecuteRequest,
    ExecuteResponse,
    PromptCompilerService,
    SecurityPolicyError,
    ServerSecurityLimits,
    StreamProgressEvent,
)
from .config import Settings, load_env_mapping
from .engineer import (
    EngineerRequest,
    EngineerResponse,
    RunRequest,
    RunResponse,
    engineer_prompt,
    execute_engineered_run,
)
from .pir import PIR, Contract
from .pir import Request as AnalyzeRequest
from .providers.base import (
    InvalidOutput,
    ModelUnavailableError,
    Provider,
    ProviderError,
    ProviderTimeout,
    Unavailable,
)
from .providers.groq import GroqProvider
from .routing import (
    ROUTER_VERSION,
    RoutingConfig,
    StrategyPlan,
    TechniqueDefinition,
    default_registry,
    route_strategy,
)


class RouteRequest(Contract):
    pir: PIR
    config: RoutingConfig = RoutingConfig()


class TechniquesResponse(Contract):
    router_version: str
    executable: bool = False
    multi_technique_composition_supported: bool = False
    techniques: tuple[TechniqueDefinition, ...]


def _resolve_runtime_security(
    server_limits: ServerSecurityLimits | None,
    cors_origins: tuple[str, ...] | None,
) -> tuple[ServerSecurityLimits, tuple[str, ...]]:
    env = load_env_mapping()
    if server_limits is not None:
        limits = server_limits
    else:
        raw_allowed = env.get("ALLOWED_GROQ_MODELS", "")
        allowed = tuple(m.strip() for m in raw_allowed.split(",") if m.strip())
        raw_conc = env.get("MAX_CONCURRENT_EXECUTIONS", "")
        max_conc = 4
        if raw_conc.isdigit():
            parsed_conc = int(raw_conc)
            if 1 <= parsed_conc <= 32:
                max_conc = parsed_conc
        limits = ServerSecurityLimits(
            allowed_models=allowed,
            max_concurrent_executions=max_conc,
        )

    if cors_origins is not None:
        origins = cors_origins
    else:
        raw_cors = env.get("CORS_ALLOWED_ORIGINS", "")
        origins = (
            tuple(o.strip() for o in raw_cors.split(",") if o.strip())
            if raw_cors.strip()
            else ("http://localhost:5173", "http://127.0.0.1:5173")
        )

    return limits, origins


def create_app(
    provider: Provider | None = None,
    *,
    server_limits: ServerSecurityLimits | None = None,
    cors_origins: tuple[str, ...] | None = None,
) -> FastAPI:
    env = load_env_mapping()
    mode = env.get("APP_ENV", "development")
    if mode not in ("production", "development") or (
        env.get("RENDER") and mode != "production"
    ):
        raise ValueError("Set APP_ENV=production on Render")
    production = mode == "production"
    api = FastAPI(
        title="PromptCompiler", openapi_url=None if production else "/openapi.json"
    )
    local = APIRouter()
    registry = default_registry()
    eff_limits, eff_origins = _resolve_runtime_security(server_limits, cors_origins)
    service = PromptCompilerService(server_limits=eff_limits, registry=registry)

    if production:
        from .public import register_public

        eff_origins = register_public(api, env, provider)

    if eff_origins:
        api.add_middleware(
            CORSMiddleware,
            allow_origins=list(eff_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    def _resolve_provider(model_override: str | None = None) -> Provider:
        if (
            model_override is not None
            and eff_limits.allowed_models
            and model_override not in eff_limits.allowed_models
        ):
            raise SecurityPolicyError(
                f"Model '{model_override}' is not in the server allowed model list."
            )
        if provider is not None:
            return provider
        base_settings = Settings.environment()
        if model_override is not None:
            base_settings = base_settings.model_copy(update={"model": model_override})
        return GroqProvider(base_settings)

    @api.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        if request.url.path == "/api/v1/analyze":
            return JSONResponse(
                status_code=422,
                content={
                    "detail": "Send only instruction as a nonblank string of 1 to 12000 characters."
                },
            )
        return JSONResponse(
            status_code=422,
            content={"detail": "Invalid request body."},
        )

    @api.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @local.post("/api/v1/analyze")
    async def endpoint(body: AnalyzeRequest) -> Analysis:
        try:
            adapter = _resolve_provider()
            return await analyze(body, adapter)
        except (ValidationError, Unavailable):
            raise HTTPException(503, "Provider unavailable or unconfigured") from None
        except ProviderTimeout:
            raise HTTPException(504, "Provider timeout") from None
        except InvalidOutput:
            raise HTTPException(502, "Invalid provider output") from None
        except ModelUnavailableError:
            raise HTTPException(
                502,
                "Configured model is unavailable or not found on provider. Check GROQ_MODEL.",
            ) from None
        except ProviderError:
            raise HTTPException(502, "Provider request failed") from None

    @api.get("/api/v1/techniques")
    async def list_techniques() -> TechniquesResponse:
        return TechniquesResponse(
            router_version=ROUTER_VERSION,
            executable=False,
            techniques=registry.all(),
        )

    @local.post("/api/v1/route")
    async def route_endpoint(request: Request) -> StrategyPlan:
        raw = await request.body()
        try:
            parsed = RouteRequest.model_validate_json(raw)
        except ValidationError as exc:
            return JSONResponse(  # type: ignore[return-value]
                status_code=422,
                content={
                    "detail": exc.errors(
                        include_input=False, include_context=False, include_url=False
                    )
                },
            )
        return route_strategy(parsed.pir, parsed.config, registry=registry)

    @local.post("/api/v1/engineer")
    async def engineer_endpoint(request: Request) -> EngineerResponse:
        t_req_start = time.perf_counter()
        raw = await request.body()
        try:
            parsed = EngineerRequest.model_validate_json(raw)
        except ValidationError as exc:
            return JSONResponse(  # type: ignore[return-value]
                status_code=422,
                content={
                    "detail": exc.errors(
                        include_input=False, include_context=False, include_url=False
                    )
                },
            )
        try:
            if (
                parsed.model is not None
                and eff_limits.allowed_models
                and parsed.model not in eff_limits.allowed_models
            ):
                raise SecurityPolicyError(
                    f"Model '{parsed.model}' is not in the server allowed model list."
                )
            active_provider: Provider | None = None
            config_err: str | None = None
            if parsed.use_llm_analysis:
                try:
                    active_provider = _resolve_provider(parsed.model)
                except (ValidationError, Unavailable) as exc:
                    config_err = (
                        f"Provider unavailable or unconfigured ({type(exc).__name__})"
                    )
            result = await engineer_prompt(
                parsed, provider=active_provider, llm_error_reason=config_err
            )
            total_req_secs = round(
                max(
                    result.timings.total_request_seconds,
                    time.perf_counter() - t_req_start,
                ),
                6,
            )
            return result.model_copy(
                update={
                    "timings": result.timings.model_copy(
                        update={"total_request_seconds": total_req_secs}
                    )
                }
            )
        except SecurityPolicyError as exc:
            raise HTTPException(400, str(exc)) from None

    @local.post("/api/v1/run")
    async def run_endpoint(request: Request) -> RunResponse:
        raw = await request.body()
        try:
            parsed = RunRequest.model_validate_json(raw)
        except ValidationError as exc:
            return JSONResponse(  # type: ignore[return-value]
                status_code=422,
                content={
                    "detail": exc.errors(
                        include_input=False, include_context=False, include_url=False
                    )
                },
            )
        try:
            adapter = _resolve_provider(parsed.model)
        except SecurityPolicyError as exc:
            raise HTTPException(400, str(exc)) from None
        except (ValidationError, Unavailable):
            raise HTTPException(503, "Provider unavailable or unconfigured") from None
        return await execute_engineered_run(parsed, adapter)

    @local.post("/api/v1/compile")
    async def compile_endpoint(request: Request) -> CompileResponse:
        raw = await request.body()
        try:
            parsed = CompileRequest.model_validate_json(raw)
        except ValidationError as exc:
            return JSONResponse(  # type: ignore[return-value]
                status_code=422,
                content={
                    "detail": exc.errors(
                        include_input=False, include_context=False, include_url=False
                    )
                },
            )
        try:
            return service.compile_pir(parsed)
        except SecurityPolicyError as exc:
            raise HTTPException(400, str(exc)) from None

    @local.post("/api/v1/execute")
    async def execute_endpoint(request: Request) -> ExecuteResponse:
        raw = await request.body()
        try:
            parsed = ExecuteRequest.model_validate_json(raw)
        except ValidationError as exc:
            return JSONResponse(  # type: ignore[return-value]
                status_code=422,
                content={
                    "detail": exc.errors(
                        include_input=False, include_context=False, include_url=False
                    )
                },
            )
        try:
            adapter = _resolve_provider()
        except (ValidationError, Unavailable):
            raise HTTPException(503, "Provider unavailable or unconfigured") from None

        try:
            return await service.execute(parsed, adapter)
        except SecurityPolicyError as exc:
            raise HTTPException(400, str(exc)) from None

    @local.post("/api/v1/execute/stream")
    async def execute_stream_endpoint(request: Request) -> StreamingResponse:
        raw = await request.body()
        try:
            parsed = ExecuteRequest.model_validate_json(raw)
        except ValidationError as exc:
            return JSONResponse(  # type: ignore[return-value]
                status_code=422,
                content={
                    "detail": exc.errors(
                        include_input=False, include_context=False, include_url=False
                    )
                },
            )
        try:
            adapter = _resolve_provider()
            ctx = service.create_execution_context(parsed, adapter)
        except SecurityPolicyError as exc:
            raise HTTPException(400, str(exc)) from None
        except (ValidationError, Unavailable):
            raise HTTPException(503, "Provider unavailable or unconfigured") from None

        queue: asyncio.Queue[StreamProgressEvent | dict[str, object] | None] = (
            asyncio.Queue()
        )

        async def _on_event(ev: StreamProgressEvent) -> None:
            await queue.put(ev)

        async def _runner() -> None:
            try:
                res = await service.execute(
                    parsed, adapter, on_event=_on_event, ctx=ctx
                )
                await queue.put(
                    {
                        "event_id": "svc-final",
                        "event_type": "result",
                        "data": {
                            "execution_status": res.execution_status.value,
                            "final_output": res.final_output,
                            "plan_id": (
                                res.compiled_plan.plan_id if res.compiled_plan else None
                            ),
                            "limitations": list(res.limitations),
                            "questions": list(res.questions),
                            "failure_reason": res.failure_reason,
                            "usage": res.usage.model_dump(mode="json"),
                            "simulated": res.simulated,
                        },
                    }
                )
            except asyncio.CancelledError:
                raise
            except (
                ProviderError,
                ValidationError,
                SecurityPolicyError,
                RuntimeError,
                ValueError,
            ):
                await queue.put(
                    {
                        "event_id": "svc-err",
                        "event_type": "execution_failed",
                        "data": {
                            "detail": "Execution stream terminated due to an internal error."
                        },
                    }
                )
            finally:
                await queue.put(None)

        task = asyncio.create_task(_runner())

        async def _event_stream() -> AsyncIterator[str]:
            try:
                while True:
                    if await request.is_disconnected():
                        ctx.cancel("Client disconnected from SSE stream")
                        task.cancel()
                        with suppress(asyncio.CancelledError):
                            await task
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.05)
                    except TimeoutError:
                        continue
                    if item is None:
                        break
                    if isinstance(item, StreamProgressEvent):
                        payload = item.model_dump(mode="json")
                        ev_id = item.event_id
                        ev_type = item.event_type
                    else:
                        payload = item
                        ev_id = str(item.get("event_id", "svc-final"))
                        ev_type = str(item.get("event_type", "result"))
                    serialized = json.dumps(payload)
                    yield f"id: {ev_id}\nevent: {ev_type}\ndata: {serialized}\n\n"
            finally:
                if not task.done():
                    ctx.cancel("SSE stream closed")
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    if not production:
        api.include_router(local)
    return api


app = create_app()
