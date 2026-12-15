import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    api_key: SecretStr
    model: str = Field(pattern=r"^\S+$")
    timeout: float = Field(default=30, gt=0, le=120)
    retries: int = Field(default=1, ge=0, le=3)
    response_format: Literal["json_schema", "json_object", "text"] = "json_object"

    @classmethod
    def environment(cls) -> "Settings":
        return cls.model_validate(
            {
                "api_key": os.getenv("GROQ_API_KEY", ""),
                "model": os.getenv("GROQ_MODEL", ""),
                "timeout": os.getenv("GROQ_TIMEOUT_SECONDS", "30"),
                "retries": os.getenv("GROQ_RETRIES", "1"),
                "response_format": os.getenv("GROQ_RESPONSE_FORMAT", "json_object"),
            }
        )
