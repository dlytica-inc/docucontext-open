"""Libraries from before the access principal existed."""

import copy

import pytest

from api.v1.library_access import LibraryAccessBackfillBody, backfill_endpoint
from services.library_access_backfill import run_library_access_backfill

pytestmark = pytest.mark.asyncio


@pytest.fixture
def old(world):
    world.library("f1", "Policies", allowed_principals=None)
    world.library("f2", "Board", allowed_principals=None)
    world.library("s1", "Saved search", query_data="{}", allowed_principals=None)
    world.chunk("c1", "a.pdf", "f1", allowed_principals=["g:x:t:all"])
    world.chunk("c2", "b.pdf", "f1", owner=None, allowed_principals=None)
    world.chunk("c3", "c.pdf", "f2", owner=None, allowed_principals=None)
    world.chunk("c4", "d.pdf", allowed_principals=None)
    return world


async def _run(world, **kwargs):
    return await run_library_access_backfill(world.engine, "documents", **kwargs)


async def test_a_dry_run_only_counts(old):
    before = copy.deepcopy(old.engine.data)
    result = await _run(old)
    assert old.engine.data == before
    assert result["dry_run"] is True
    assert [
        (r["name"], r["filter_to_update"], r["chunks_to_update"], r["chunks_without_owner"])
        for r in result["libraries"]
    ] == [("Policies", True, 2, 1), ("Board", True, 1, 1)]


async def test_it_opens_libraries_and_running_it_again_changes_nothing(old):
    old.answer("ana", {"Policies": "read"})
    await _run(old, dry_run=False)
    docs = old.engine.data["documents"]
    assert docs["c1"]["allowed_principals"] == ["g:x:t:all", "collection:f1"]
    assert "owner" not in docs["c2"]
    assert not docs["c4"]["allowed_principals"]
    assert ("knowledge_filters", "allowed_principals") in old.engine.keyword_fields
    await old.arrive("ana")
    assert "c1" in await old.sees("ana")

    before = copy.deepcopy(old.engine.data)
    again = await _run(old, dry_run=False)
    assert old.engine.data == before
    assert all(r["chunks_updated"] == 0 for r in again["libraries"])


async def test_ownerless_documents_stay_open_until_they_get_an_owner(old):
    await _run(old, dry_run=False)
    await old.arrive("ana")
    assert await old.sees("ana") == {"c2", "c3"}

    await _run(old, dry_run=False, library="Policies", assign_owner="machine")
    assert old.engine.data["documents"]["c2"]["owner"] == "machine"
    assert await old.sees("ana") == {"c3"}


@pytest.mark.parametrize(
    "bad",
    [
        {"assign_owner": "machine"},
        {"library": "Policies", "assign_owner": " "},
        {"library": "Nope"},
    ],
)
async def test_bad_requests_change_nothing(old, bad):
    before = copy.deepcopy(old.engine.data)
    with pytest.raises(ValueError):
        await _run(old, dry_run=False, **bad)
    assert old.engine.data == before


async def test_giving_an_owner_needs_rbac(old, monkeypatch):
    monkeypatch.setattr("api.v1.library_access.get_index_name", lambda: "documents")
    body = LibraryAccessBackfillBody(library="Policies", assign_owner="machine")
    monkeypatch.setenv("OPENRAG_RBAC_ENFORCE", "false")
    assert (await backfill_endpoint(body, old.person("root"))).status_code == 403
    monkeypatch.setenv("OPENRAG_RBAC_ENFORCE", "true")
    assert (await backfill_endpoint(body, old.person("root"))).status_code == 200


async def test_the_route_is_for_administrators():
    from fastapi import FastAPI

    from app.routes.public_v1 import register_public_v1_routes
    from db.seed import ROLE_PERMISSION_MAP

    app = FastAPI()
    register_public_v1_routes(app)
    assert any(getattr(r, "path", "") == "/v1/library-access/backfill" for r in app.routes)
    holders = {role for role, perms in ROLE_PERMISSION_MAP.items() if "config:write" in perms}
    assert holders == {"admin"}
