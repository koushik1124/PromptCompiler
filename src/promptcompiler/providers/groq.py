import asyncio

import httpx
from pydantic import BaseModel, ValidationError

from ..config import Settings
from .base import (
    Completion,
    InvalidOutput,
    ProviderError,
    ProviderTimeout,
    Unavailable,
    Usage,
)


class Message(BaseModel):
    content: str


class Choice(BaseModel):
    message: Message


class Envelope(BaseModel):
    choices: list[Choice]
    usage: dict[str, object] | None = None


class GroqProvider:
    name = "groq"

    def __init__(
        self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
    ):
        self.settings = settings
        self.model = settings.model
        self.transport = transport

    async def complete(
        self, system: str, user: str, schema: dict[str, object]
    ) -> Completion:
        cfg = self.settings
        key = cfg.api_key.get_secret_value()
        if (
            not key
            or not key.isascii()
            or not key.isprintable()
            or " " in key
            or key in self.model
            or key in user
        ):
            raise Unavailable()
        body: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if cfg.temperature is not None:
            body["temperature"] = cfg.temperature
        if cfg.response_format == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "extraction", "strict": True, "schema": schema},
            }
        elif cfg.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(
            timeout=cfg.timeout, transport=self.transport
        ) as client:
            for attempt in range(1, cfg.retries + 2):
                try:
                    async with asyncio.timeout(cfg.timeout):
                        response = await client.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {key}"},
                            json=body,
                        )
                except (TimeoutError, httpx.TimeoutException):
                    failure: ProviderError = ProviderTimeout()
                except httpx.RequestError:
                    failure = Unavailable()
                else:
                    if response.is_success:
                        return self._parse(response, attempt, key)
                    if response.status_code not in (408, 429, 500, 502, 503, 504):
                        raise ProviderError()
                    failure = Unavailable()
                if attempt > cfg.retries:
                    raise failure
                await asyncio.sleep(0.25 * 2 ** (attempt - 1))
        raise Unavailable()

    @staticmethod
    def _parse(response: httpx.Response, attempt: int, key: str) -> Completion:
        try:
            envelope = Envelope.model_validate_json(response.content)
            content = envelope.choices[0].message.content
            if key in content:
                raise InvalidOutput()
            data = envelope.usage
            usage = (
                Usage.model_validate(
                    {k: data[k] for k in Usage.model_fields if k in data}
                )
                if data
                else None
            )
            return Completion(content, usage, attempt)
        except (ValidationError, IndexError):
            raise InvalidOutput() from None
