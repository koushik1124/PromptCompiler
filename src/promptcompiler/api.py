from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .analyzer import Analysis, analyze
from .config import Settings
from .pir import Request as AnalyzeRequest
from .providers.base import (
    InvalidOutput,
    Provider,
    ProviderError,
    ProviderTimeout,
    Unavailable,
)
from .providers.groq import GroqProvider


def create_app(provider: Provider | None = None) -> FastAPI:
    api = FastAPI(title="PromptCompiler")

    @api.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Send only instruction as a nonblank string of 1 to 12000 characters."
            },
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

    return api


app = create_app()
