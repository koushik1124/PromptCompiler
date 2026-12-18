import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr

DEFAULT_DOTENV_PATH = Path(".env")


def load_env_mapping(dotenv_path: Path | None = None) -> dict[str, str]:
    """Load configuration values from .env with OS environment variables taking precedence."""
    path = dotenv_path if dotenv_path is not None else DEFAULT_DOTENV_PATH
    merged: dict[str, str] = {}
    if path.is_file():
        for key, value in dotenv_values(path).items():
            if value is not None:
                merged[key] = value
    for key, value in os.environ.items():
        merged[key] = value
    return merged


def _parse_csv(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    api_key: SecretStr
    model: str = Field(pattern=r"^\S+$")
    timeout: float = Field(default=30, gt=0, le=120)
    retries: int = Field(default=1, ge=0, le=3)
    response_format: Literal["json_schema", "json_object", "text"] = "json_object"
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_output_tokens: int | None = Field(default=None, ge=1, le=32768)
    base_retry_delay_seconds: float = Field(default=0.25, gt=0, le=30.0)
    max_retry_delay_seconds: float = Field(default=30.0, gt=0, le=120.0)
    allowed_models: tuple[str, ...] = ()
    cors_origins: tuple[str, ...] = ()
    max_concurrent_executions: int = Field(default=4, ge=1, le=32)

    @classmethod
    def environment(cls, dotenv_path: Path | None = None) -> "Settings":
        env = load_env_mapping(dotenv_path)
        raw_temp = env.get("GROQ_TEMPERATURE")
        raw_top_p = env.get("GROQ_TOP_P")
        raw_max_out = env.get("GROQ_MAX_OUTPUT_TOKENS")
        return cls.model_validate(
            {
                "api_key": env.get("GROQ_API_KEY", ""),
                "model": env.get("GROQ_MODEL", ""),
                "timeout": env.get("GROQ_TIMEOUT_SECONDS", "30"),
                "retries": env.get(
                    "GROQ_RETRIES", "0" if env.get("APP_ENV") == "production" else "1"
                ),
                "response_format": env.get("GROQ_RESPONSE_FORMAT", "json_object"),
                "temperature": raw_temp if raw_temp not in (None, "") else None,
                "top_p": raw_top_p if raw_top_p not in (None, "") else None,
                "max_output_tokens": (
                    raw_max_out if raw_max_out not in (None, "") else None
                ),
                "allowed_models": _parse_csv(env.get("ALLOWED_GROQ_MODELS")),
                "cors_origins": _parse_csv(env.get("CORS_ALLOWED_ORIGINS")),
                "max_concurrent_executions": env.get("MAX_CONCURRENT_EXECUTIONS", "4"),
            }
        )
