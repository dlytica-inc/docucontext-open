"""OPENRAG_OPENSEARCH_SERVICE_AUTH: how the backend's own OpenSearch clients sign in outside oss mode."""

import pytest

from config import settings


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("OPENSEARCH_USERNAME", "admin")
    monkeypatch.setenv("OPENSEARCH_PASSWORD", "test-only")
    monkeypatch.setenv("OPENRAG_SERVICE_TOKEN", "service-jwt")
    monkeypatch.delenv("OPENRAG_OPENSEARCH_SERVICE_AUTH", raising=False)


@pytest.mark.parametrize(
    ("mode", "auth", "token"),
    [
        ("on_prem", None, True),
        ("saas", None, True),
        ("on_prem", "token", True),
        ("on_prem", " Basic ", False),
        ("saas", "basic", False),
        ("oss", None, False),
        ("oss", "token", False),
    ],
)
def test_which_sign_in_is_used(monkeypatch, mode, auth, token):
    monkeypatch.setenv("OPENRAG_RUN_MODE", mode)
    if auth is not None:
        monkeypatch.setenv("OPENRAG_OPENSEARCH_SERVICE_AUTH", auth)
    assert settings.opensearch_service_uses_token() is token


def test_an_unknown_value_is_refused(monkeypatch):
    monkeypatch.setenv("OPENRAG_RUN_MODE", "on_prem")
    monkeypatch.setenv("OPENRAG_OPENSEARCH_SERVICE_AUTH", "bsic")
    with pytest.raises(RuntimeError, match="OPENRAG_OPENSEARCH_SERVICE_AUTH"):
        settings.opensearch_service_uses_token()


def test_basic_outside_oss_needs_the_password(monkeypatch):
    monkeypatch.setenv("OPENRAG_RUN_MODE", "on_prem")
    monkeypatch.setenv("OPENRAG_OPENSEARCH_SERVICE_AUTH", "basic")
    monkeypatch.delenv("OPENSEARCH_PASSWORD")
    monkeypatch.setattr(settings, "OPENSEARCH_PASSWORD", None)
    with pytest.raises(RuntimeError, match="OPENSEARCH_PASSWORD"):
        settings.opensearch_service_uses_token()


@pytest.fixture
def made(monkeypatch):
    """Which client factory each caller used."""
    calls = []
    monkeypatch.setattr(
        settings.clients,
        "create_opensearch_client_from_jwt",
        lambda t: calls.append("token") or object(),
    )
    monkeypatch.setattr(
        settings.clients,
        "create_basic_opensearch_client",
        lambda u, p: calls.append(f"basic:{u}") or object(),
    )
    return calls


def test_index_admin_client_follows_the_switch(monkeypatch, made):
    monkeypatch.setenv("OPENRAG_RUN_MODE", "on_prem")
    settings.clients.create_index_admin_opensearch_client("user-jwt")
    monkeypatch.setenv("OPENRAG_OPENSEARCH_SERVICE_AUTH", "basic")
    settings.clients.create_index_admin_opensearch_client("user-jwt")
    assert made == ["token", "basic:admin"]


def test_principal_lookup_client_follows_the_switch(monkeypatch, made):
    from services.dls_principal_service import DLSPrincipalService

    monkeypatch.setenv("OPENRAG_RUN_MODE", "on_prem")
    monkeypatch.setenv("OPENRAG_OPENSEARCH_SERVICE_AUTH", "basic")
    svc = DLSPrincipalService.__new__(DLSPrincipalService)
    svc.opensearch_client = None
    svc._admin_opensearch_client = None
    getter = next(n for n in dir(svc) if "client" in n and callable(getattr(svc, n)))
    getattr(svc, getter)()
    assert made == ["basic:admin"]


def test_no_caller_decides_by_run_mode_alone():
    """Every place that reads the service token asks the switch first."""
    from pathlib import Path

    src = Path(settings.__file__).parents[1]
    for rel in (
        "app/lifespan.py",
        "api/settings/endpoints.py",
        "services/dls_principal_service.py",
        "config/settings.py",
    ):
        lines = (src / rel).read_text().splitlines()
        for i, line in enumerate(lines):
            if "= get_openrag_service_token()" in line:
                assert "opensearch_service_uses_token()" in lines[i - 1], f"{rel}:{i + 1}"
