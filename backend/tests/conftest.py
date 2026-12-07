import pytest

from app.config import Config
from app.utils.zep import clear_zep_client_cache


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch):
    """Keep tests independent of the developer's .env (scenario, graph backend)."""
    monkeypatch.setattr(Config, "SCENARIO", "product")
    monkeypatch.setattr(Config, "GRAPH_BACKEND", "zep")
    monkeypatch.setattr(Config, "LOCAL_GRAPH_EXTRACT", "persona")
    monkeypatch.setenv("LLM_STREAM", "false")
    clear_zep_client_cache()
    yield
    clear_zep_client_cache()
