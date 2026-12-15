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


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    api_key: SecretStr
    model: str = Field(pattern=r"^\S+$")
    timeout: float = Field(default=30, gt=0, le=120)
    retries: int = Field(default=1, ge=0, le=3)
    response_format: Literal["json_schema", "json_object", "text"] = "json_object"
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    base_retry_delay_seconds: float = Field(default=0.25, gt=0, le=30.0)
    max_retry_delay_seconds: float = Field(default=30.0, gt=0, le=120.0)

    @classmethod
    def environment(cls, dotenv_path: Path | None = None) -> "Settings":
        env = load_env_mapping(dotenv_path)
        raw_temp = env.get("GROQ_TEMPERATURE")
        return cls.model_validate(
            {
                "api_key": env.get("GROQ_API_KEY", ""),
                "model": env.get("GROQ_MODEL", ""),
                "timeout": env.get("GROQ_TIMEOUT_SECONDS", "30"),
                "retries": env.get("GROQ_RETRIES", "1"),
                "response_format": env.get("GROQ_RESPONSE_FORMAT", "json_object"),
                "temperature": raw_temp if raw_temp not in (None, "") else None,
            }
        )
