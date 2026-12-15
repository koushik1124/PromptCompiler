from dataclasses import dataclass
from typing import Protocol

from pydantic import NonNegativeInt

from ..pir import Contract


class ProviderError(Exception):
    pass


class Unavailable(ProviderError):
    pass


class ProviderTimeout(ProviderError):
    pass


class InvalidOutput(ProviderError):
    pass


class Usage(Contract):
    prompt_tokens: NonNegativeInt | None = None
    completion_tokens: NonNegativeInt | None = None
    total_tokens: NonNegativeInt | None = None


@dataclass(frozen=True)
class Completion:
    content: str
    usage: Usage | None = None
    attempts: int = 1


class Provider(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def model(self) -> str: ...
    async def complete(
        self, system: str, user: str, schema: dict[str, object]
    ) -> Completion: ...


class FakeProvider:
    name = "fake"
    model = "fixture"

    def __init__(self, result: Completion | ProviderError):
        self.result = result
        self.calls: list[tuple[str, str, dict[str, object]]] = []

    async def complete(
        self, system: str, user: str, schema: dict[str, object]
    ) -> Completion:
        self.calls.append((system, user, schema))
        if isinstance(self.result, ProviderError):
            raise self.result
        return self.result
