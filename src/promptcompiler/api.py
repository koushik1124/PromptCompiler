from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .analyzer import Analysis, analyze
from .config import Settings
from .pir import PIR, Contract
from .pir import Request as AnalyzeRequest
from .providers.base import (
    InvalidOutput,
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


def create_app(provider: Provider | None = None) -> FastAPI:
    api = FastAPI(title="PromptCompiler")
    registry = default_registry()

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
            content={"detail": jsonable_encoder(exc.errors())},
        )

    @api.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post("/api/v1/analyze")
    async def endpoint(body: AnalyzeRequest) -> Analysis:
        try:
            adapter = (
                provider
                if provider is not None
                else GroqProvider(Settings.environment())
            )
            return await analyze(body, adapter)
        except (ValidationError, Unavailable):
            raise HTTPException(503, "Provider unavailable or unconfigured") from None
        except ProviderTimeout:
            raise HTTPException(504, "Provider timeout") from None
        except InvalidOutput:
            raise HTTPException(502, "Invalid provider output") from None
        except ProviderError:
            raise HTTPException(502, "Provider request failed") from None

    @api.get("/api/v1/techniques")
    async def list_techniques() -> TechniquesResponse:
        return TechniquesResponse(
            router_version=ROUTER_VERSION,
            executable=False,
            techniques=registry.all(),
        )

    @api.post("/api/v1/route")
    async def route_endpoint(request: Request) -> StrategyPlan:
        raw = await request.body()
        try:
            parsed = RouteRequest.model_validate_json(raw)
        except ValidationError as exc:
            return JSONResponse(  # type: ignore[return-value]
                status_code=422,
                content={"detail": jsonable_encoder(exc.errors())},
            )
        return route_strategy(parsed.pir, parsed.config, registry=registry)

    return api


app = create_app()
