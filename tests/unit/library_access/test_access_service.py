"""Asking the service, reading its answer, and how long an answer lives."""

import httpx
import pytest

from config import settings
from services.library_access_service import Library, LibraryAnswer, parse_answer, resolve_grants

pytestmark = pytest.mark.asyncio


async def test_the_persons_own_token_is_sent(world):
    world.answer("ana", {"Policies": "read"})
    await world.arrive("ana")
    [request] = world.access.requests
    assert request.method == "GET"
    assert str(request.url) == "https://access.example.com/me/libraries"
    assert request.headers["authorization"] == "Bearer ana-token"


@pytest.mark.parametrize(
    "answer",
    [
        401,
        403,
        404,
        500,
        204,
        302,
        httpx.ConnectTimeout("slow"),
        [],
        {"libraries": ["Policies"]},
        {"all_libraries": "manage"},
        {"libraries": {}, "all_libraries": True},
        {"libraries": {}, "all_libraries": "read"},
        {"libraries": {"Policies": "owner"}},
        {"libraries": {"Policies": 3}},
    ],
)
async def test_anything_but_a_sound_answer_opens_nothing(world, answer):
    world.library("f1", "Policies")
    world.chunk("c1", "a.pdf", "f1")
    world.access.answers["ana-token"] = answer
    await world.arrive("ana")
    assert await world.sees("ana") == set()
    assert await world.sees("ana", "knowledge_filters") == set()


async def test_one_unknown_level_does_not_spoil_the_rest():
    answer = parse_answer({"libraries": {"A": "root", "B": "read"}, "all_libraries": None})
    assert answer == LibraryAnswer("answered", {"B": "read"}, False)


async def test_a_name_two_libraries_share_opens_neither():
    libraries = [Library("1", "Same", "a"), Library("2", "Same", "b"), Library("3", "One", "a")]
    answer = LibraryAnswer("answered", {"Same": "manage", "One": "read", "Gone": "read"})
    assert resolve_grants(answer, libraries).levels == {"3": "read"}


async def test_a_private_saved_search_is_not_a_library(world):
    world.library("f1", "Policies", query_data='{"filters": {"data_sources": ["*"]}}')
    world.answer("ana", {"Policies": "manage"}, all_libraries="manage")
    await world.arrive("ana")
    assert await world.sees("ana", "knowledge_filters") == set()


async def test_answers_are_reused_for_the_cache_time_only(world, clock, monkeypatch):
    monkeypatch.setenv("OPENRAG_LIBRARY_ACCESS_CACHE_TTL", "60")
    world.answer("ana")
    await world.arrive("ana")
    clock.value += 59
    await world.arrive("ana")
    assert len(world.access.requests) == 1
    clock.value += 2
    await world.arrive("ana")
    assert len(world.access.requests) == 2


async def test_the_cache_time_is_capped(monkeypatch):
    monkeypatch.setenv("OPENRAG_LIBRARY_ACCESS_CACHE_TTL", "86400")
    assert settings.get_library_access_cache_ttl_seconds() == 300
    monkeypatch.setenv("OPENRAG_LIBRARY_ACCESS_CACHE_TTL", "-5")
    assert settings.get_library_access_cache_ttl_seconds() == 0


async def test_an_outage_is_forgotten_quickly_and_never_counts_as_access(world, clock):
    world.library("f1", "Policies")
    world.chunk("c1", "a.pdf", "f1")
    world.access.answers["ana-token"] = 500
    await world.arrive("ana")
    await world.arrive("ana")
    assert len(world.access.requests) == 1
    assert await world.sees("ana") == set()

    world.answer("ana", {"Policies": "read"})
    clock.value += 6
    await world.arrive("ana")
    assert await world.sees("ana") == {"c1"}


async def test_an_outage_after_access_closes_the_library(world, clock):
    world.library("f1", "Policies")
    world.chunk("c1", "a.pdf", "f1")
    world.answer("ana", {"Policies": "read"})
    await world.arrive("ana")
    world.access.answers["ana-token"] = 503
    clock.value += 61
    await world.arrive("ana")
    assert await world.sees("ana") == set()


async def test_a_refusal_of_one_token_is_not_kept_for_another(world):
    world.library("f1", "Policies")
    world.chunk("c1", "a.pdf", "f1")
    world.answer("ana", {"Policies": "read"})
    await world.arrive("ana", jwt_token="Bearer expired")
    assert await world.sees("ana") == set()
    await world.arrive("ana")
    assert await world.sees("ana") == {"c1"}


@pytest.mark.parametrize("token", ["Basic c2VjcmV0", "Basic", "", None])
async def test_a_password_is_never_sent(world, token):
    await world.arrive("ana", jwt_token=token)
    assert world.access.requests == []


async def test_an_api_key_uses_its_owners_answer_and_sends_nothing(world, clock):
    world.library("f1", "Policies")
    world.chunk("c1", "a.pdf", "f1")
    world.answer("ana", {"Policies": "read"})
    key = {"provider": "api_key", "jwt_token": "Bearer minted-here"}
    await world.arrive("ana", **key)
    assert await world.sees("ana") == set()

    await world.arrive("ana")
    await world.arrive("ana", **key)
    assert await world.sees("ana") == {"c1"}  # and the person's own session is not cut off

    clock.value += 61
    await world.arrive("ana", **key)
    assert await world.sees("ana") == set()
    assert all("minted" not in r.headers["authorization"] for r in world.access.requests)


async def test_nothing_is_asked_without_the_setting(unmanaged_world):
    world = unmanaged_world
    world.library("f1", "Policies")
    world.chunk("c1", "a.pdf", "f1")
    world.answer("ana", {"Policies": "manage"}, all_libraries="manage")
    await world.arrive("ana")
    assert world.access.requests == []
    assert await world.sees("ana") == set()
