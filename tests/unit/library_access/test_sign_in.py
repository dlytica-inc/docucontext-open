"""The default role: only for a person the library access service answered 200 for."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from auth.request_identity import _stage_roles
from config import settings

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _rbac(monkeypatch):
    monkeypatch.setenv("OPENRAG_RBAC_ENFORCE", "true")
    monkeypatch.setenv("OPENRAG_LIBRARY_ACCESS_DEFAULT_ROLE", "user")


async def _sign_in(world, claims=None):
    request = SimpleNamespace(state=SimpleNamespace())
    await _stage_roles(request, claims or {}, world.person("ana"))
    return request.state.jwt_roles


async def test_a_known_person_without_a_role_gets_the_default(world):
    world.answer("ana")
    assert await _sign_in(world) == ["user"]


@pytest.mark.parametrize("answer", [401, 403, 500, {"libraries": None}])
async def test_nobody_else_does(world, answer):
    world.access.answers["ana-token"] = answer
    with pytest.raises(HTTPException) as refused:
        await _sign_in(world)
    assert refused.value.status_code == 401


async def test_a_role_in_the_token_wins_and_nothing_is_asked(world):
    world.answer("ana")
    claims = {settings.get_jwt_roles_claim(): [settings.get_role_claim_admin()]}
    assert await _sign_in(world, claims) == ["admin"]
    assert world.access.requests == []


@pytest.mark.parametrize("role", ["", "admin", " Admin ", "superuser"])
async def test_no_default_and_never_admin(world, monkeypatch, role):
    monkeypatch.setenv("OPENRAG_LIBRARY_ACCESS_DEFAULT_ROLE", role)
    world.answer("ana", all_libraries="manage")
    with pytest.raises(HTTPException):
        await _sign_in(world)


async def test_the_default_needs_the_service(unmanaged_world):
    unmanaged_world.answer("ana")
    with pytest.raises(HTTPException):
        await _sign_in(unmanaged_world)
