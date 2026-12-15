from pathlib import Path

import pytest

from promptcompiler import config
from promptcompiler.config import Settings


def test_dotenv_loading_and_os_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "GROQ_API_KEY=dotenv-key\nGROQ_MODEL=dotenv-model\nGROQ_TIMEOUT_SECONDS=45\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_TIMEOUT_SECONDS", raising=False)

    monkeypatch.setattr(config, "DEFAULT_DOTENV_PATH", dotenv_file)
    loaded = Settings.environment()
    assert loaded.api_key.get_secret_value() == "dotenv-key"
    assert loaded.model == "dotenv-model"
    assert loaded.timeout == 45.0

    # OS environment variables take strict precedence over .env
    monkeypatch.setenv("GROQ_MODEL", "os-model-override")
    overridden = Settings.environment()
    assert overridden.api_key.get_secret_value() == "dotenv-key"
    assert overridden.model == "os-model-override"
