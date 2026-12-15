"""Explicit invocation only. This file is outside pytest's discovery pattern."""

import os

import pytest

from promptcompiler.analyzer import analyze
from promptcompiler.config import Settings
from promptcompiler.pir import Request
from promptcompiler.providers.groq import GroqProvider


@pytest.mark.skipif(
    os.getenv("RUN_GROQ_LIVE") != "1", reason="Live calls require opt-in"
)
async def test_live() -> None:
    settings = Settings.environment()
    assert settings.api_key.get_secret_value()
    request = Request(instruction="Write a poem about rain in exactly four lines.")
    result = await analyze(request, GroqProvider(settings))
    assert result.pir.original_instruction == request.instruction
    assert result.pir.primary_objective and not result.clarification_required
    assert any("four" in item.text for item in result.pir.explicit_constraints)
