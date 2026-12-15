from pathlib import Path

import pytest

from promptcompiler import config


@pytest.fixture(autouse=True)
def _isolate_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent deterministic tests from reading developer workspace .env automatically."""
    monkeypatch.setattr(config, "DEFAULT_DOTENV_PATH", tmp_path / ".env.nonexistent")
