"""The backend's own OpenSearch client waits long enough to save a large document."""

import pytest

from config import settings


@pytest.fixture
def made(monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def client(**kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(settings, "AsyncOpenSearch", client)
    return seen, Stop


@pytest.mark.asyncio
async def test_the_writer_waits_longer_than_the_library_default(monkeypatch, made):
    seen, stop = made
    monkeypatch.setenv("OPENRAG_RUN_MODE", "oss")
    monkeypatch.setenv("OPENSEARCH_PASSWORD", "test-only")
    with pytest.raises(stop):
        await settings.AppClients().initialize()
    assert seen["timeout"] == settings.OPENSEARCH_WRITE_TIMEOUT_SECONDS >= 60
