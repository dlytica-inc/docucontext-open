"""Pinned issuers for forwarded JWTs (OPENRAG_JWT_TRUSTED_ISSUERS / OPENRAG_JWT_ALGORITHMS).

With trusted issuers set, a token naming any other issuer is rejected before any key is
fetched, and keys come from the trusted issuer's OIDC discovery document (jwks_uri), as
Keycloak publishes them. RS256 is accepted when configured.
"""

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

ROOT = Path(__file__).resolve().parent.parent.parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import settings, utils  # noqa: E402

KEYCLOAK = "https://auth.example.com/realms/platform"


@pytest.fixture(autouse=True)
def clear_public_key_cache():
    utils._ISSUER_PUBLIC_KEY_CACHE.clear()
    yield
    utils._ISSUER_PUBLIC_KEY_CACHE.clear()


def _rs256(issuer: str, kid: str = "k1"):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = int(time.time())
    token = jwt.encode(
        {"iss": issuer, "sub": "u-1", "username": "deepa", "exp": now + 600, "iat": now},
        key,
        algorithm="RS256",
        headers={"kid": kid},
    )
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    jwk["kid"] = kid
    return token, jwk


def _client(responses: dict):
    def get(url):
        if url not in responses:
            raise AssertionError(f"unexpected fetch: {url}")
        resp = MagicMock()
        resp.headers = {"content-type": "application/json"}
        resp.json.return_value = responses[url]
        return resp

    client = MagicMock()
    client.__enter__.return_value = client
    client.get.side_effect = get
    return client


def test_keycloak_rs256_token_verifies_through_discovery_and_jwks():
    token, jwk = _rs256(KEYCLOAK)
    client = _client(
        {
            f"{KEYCLOAK}/.well-known/openid-configuration": {
                "issuer": KEYCLOAK,
                "jwks_uri": f"{KEYCLOAK}/protocol/openid-connect/certs",
            },
            f"{KEYCLOAK}/protocol/openid-connect/certs": {"keys": [jwk]},
        }
    )
    with patch("config.utils.httpx.Client", return_value=client):
        claims = utils.verify_jwt_from_issuer(
            f"Bearer {token}", algorithms=("RS256",), trusted_issuers=(KEYCLOAK,)
        )
    assert claims is not None and claims["username"] == "deepa"


def test_a_token_naming_another_issuer_is_rejected_without_fetching_anything():
    token, _ = _rs256("https://attacker.example/realms/x")
    client = _client({})
    with patch("config.utils.httpx.Client", return_value=client):
        claims = utils.verify_jwt_from_issuer(
            token, algorithms=("RS256",), trusted_issuers=(KEYCLOAK,)
        )
    assert claims is None
    client.get.assert_not_called()


def test_a_trailing_slash_on_either_side_still_matches():
    token, jwk = _rs256(KEYCLOAK + "/")
    client = _client(
        {
            f"{KEYCLOAK}/.well-known/openid-configuration": {
                "jwks_uri": f"{KEYCLOAK}/protocol/openid-connect/certs"
            },
            f"{KEYCLOAK}/protocol/openid-connect/certs": {"keys": [jwk]},
        }
    )
    with patch("config.utils.httpx.Client", return_value=client):
        claims = utils.verify_jwt_from_issuer(
            token, algorithms=("RS256",), trusted_issuers=(KEYCLOAK,)
        )
    assert claims is not None


def test_rs256_stays_refused_unless_configured():
    token, _ = _rs256(KEYCLOAK)
    with patch("config.utils.httpx.Client", return_value=_client({})):
        assert utils.verify_jwt_from_issuer(token, trusted_issuers=(KEYCLOAK,)) is None


def test_settings_parse_issuers_and_drop_unsafe_algorithms(monkeypatch):
    monkeypatch.setenv("OPENRAG_JWT_TRUSTED_ISSUERS", f" {KEYCLOAK} , https://b.example ")
    monkeypatch.setenv("OPENRAG_JWT_ALGORITHMS", "RS256, none, HS256")
    assert settings.get_jwt_trusted_issuers() == (KEYCLOAK, "https://b.example")
    assert settings.get_jwt_algorithms() == ("RS256",)
    monkeypatch.setenv("OPENRAG_JWT_ALGORITHMS", "HS256")
    assert settings.get_jwt_algorithms() == ("ES256",)
    monkeypatch.delenv("OPENRAG_JWT_TRUSTED_ISSUERS")
    assert settings.get_jwt_trusted_issuers() == ()


def test_resolve_jwt_claims_passes_the_configuration_through(monkeypatch):
    monkeypatch.setenv("OPENRAG_JWT_VERIFY_SIGNATURE", "true")
    monkeypatch.setenv("OPENRAG_JWT_TRUSTED_ISSUERS", KEYCLOAK)
    monkeypatch.setenv("OPENRAG_JWT_ALGORITHMS", "RS256")
    seen = {}

    def fake_verify(token, **kwargs):
        seen.update(kwargs)
        return {"sub": "u"}

    monkeypatch.setattr(utils, "verify_jwt_from_issuer", fake_verify)
    assert utils.resolve_jwt_claims("tok") == {"sub": "u"}
    assert seen["trusted_issuers"] == (KEYCLOAK,)
    assert seen["algorithms"] == ("RS256",)
