"""What document-level security shows once the answer is in the person's row."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from auth.request_identity import _attach_opensearch_jwt
from connectors.base import DocumentACL
from models.tasks import FileTask, TaskStatus, UploadTask
from services import search_cache
from services.collection_membership import apply_collection_labels
from services.document_index_writer import (
    DocumentIndexChunk,
    DocumentIndexContext,
    DocumentIndexWriter,
)
from services.library_access_service import LibraryAccessUnavailable
from utils.acl_utils import should_update_acl, update_document_acl

pytestmark = pytest.mark.asyncio


def _library_world(world):
    world.library("f1", "Policies")
    world.library("f2", "Board")
    world.chunk("c1", "policy.pdf", "f1")
    world.chunk("c2", "minutes.pdf", "f2")
    return world


async def test_a_person_sees_the_library_and_its_documents_and_no_other(world):
    _library_world(world).answer("ana", {"Policies": "read"})
    await world.arrive("ana")
    assert await world.sees("ana") == {"c1"}
    assert await world.sees("ana", "knowledge_filters") == {"f1"}


async def test_managing_all_libraries_does_not_open_private_documents(world):
    _library_world(world).answer("root", all_libraries="manage")
    world.chunk("c3", "diary.pdf", owner="ben")
    await world.arrive("root")
    assert await world.sees("root") == {"c1", "c2"}


async def test_a_lost_library_is_closed_within_the_cache_time(world, clock):
    _library_world(world).answer("ana", {"Policies": "read", "Board": "read"})
    world.dls.refresh_ttl_seconds = 3600  # must not keep it open
    await world.arrive("ana")
    assert await world.sees("ana") == {"c1", "c2"}

    world.answer("ana", {"Policies": "read"})
    clock.value += 61
    await world.arrive("ana")
    assert await world.sees("ana") == {"c1"}


async def test_the_row_is_not_rewritten_while_nothing_changes(world):
    _library_world(world).answer("ana", {"Policies": "read"})
    await world.arrive("ana")
    writes = len(world.engine.writes)
    await world.arrive("ana")
    assert len(world.engine.writes) == writes


async def test_a_row_that_cannot_be_closed_stops_the_request(world, clock):
    _library_world(world).answer("ana", {"Policies": "read"})
    await world.arrive("ana")
    world.answer("ana")
    clock.value += 61
    world.engine.fail_writes_to.add("openrag_dls_principals")
    with pytest.raises(LibraryAccessUnavailable):
        await world.arrive("ana")

    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(services={"dls_principal_service": world.dls})),
        state=SimpleNamespace(),
    )
    session_manager = SimpleNamespace(get_effective_jwt_token=lambda user_id, token: token)
    with pytest.raises(HTTPException) as refused:
        await _attach_opensearch_jwt(request, world.person("ana"), session_manager)
    assert refused.value.status_code == 503


async def test_a_failed_write_that_leaves_nothing_open_is_no_reason_to_stop(world):
    _library_world(world).answer("ana", {"Policies": "read"})
    world.engine.fail_writes_to.add("openrag_dls_principals")
    await world.arrive("ana")
    assert await world.sees("ana") == set()


async def test_cached_suggestions_and_spaces_go_with_the_library(world, clock):
    _library_world(world).answer("ana", {"Policies": "read"})
    await world.arrive("ana")
    search_cache.SUGGEST_CACHE.set(("ana", "pol"), "policy.pdf")
    search_cache.SPACES_CACHE.set(("ana", ""), "space")
    world.answer("ana")
    clock.value += 61
    await world.arrive("ana")
    assert search_cache.SUGGEST_CACHE.get(("ana", "pol")) is None
    assert search_cache.SPACES_CACHE.get(("ana", "")) is None


@pytest.mark.parametrize("managed", [True, False])
async def test_a_connector_cannot_hand_out_a_library(world, monkeypatch, managed):
    if not managed:
        monkeypatch.delenv("OPENRAG_LIBRARY_ACCESS_URL")
    _library_world(world)
    connector = SimpleNamespace(
        get_current_user_principals=AsyncMock(return_value=["u:x:t:ana", " collection:f2"]),
        get_current_user_group_roles=AsyncMock(return_value=["collection:f1"]),
    )
    world.dls.connector_service = SimpleNamespace(
        connection_manager=SimpleNamespace(
            list_connections=AsyncMock(
                return_value=[SimpleNamespace(is_active=True, connection_id="1")]
            )
        ),
        get_connector=AsyncMock(return_value=connector),
    )
    world.answer("ana")
    assert await world.dls.refresh_user_principals(world.person("ana")) == ["u:x:t:ana"]
    assert await world.sees("ana") == set()


async def test_an_ingest_cannot_put_a_document_in_a_library(world, monkeypatch):
    monkeypatch.setattr(
        DocumentIndexWriter,
        "_ensure_index_and_embedding_field",
        AsyncMock(return_value="chunk_embedding"),
    )
    context = DocumentIndexContext(
        document_id="d",
        mimetype="text/plain",
        embedding_model="m",
        owner="ben",
        allowed_principals=["g:x:t:all", "collection:f1"],
    )
    chunk = DocumentIndexChunk(
        "c",
        "text",
        [0.1],
        metadata={"labels": ["collection:f1"], "allowed_principals": ["collection:f1"]},
    )
    built = DocumentIndexWriter(world.engine)._build_chunk_document(
        context=context, chunk=chunk, embedding_field="v", indexed_time="now"
    )
    assert built["allowed_principals"] == ["g:x:t:all"]
    assert "labels" not in built


async def test_joining_a_library_opens_the_document_to_its_readers(world):
    _library_world(world).answer("ana", {"Policies": "read"})
    world.chunk("new", "new.pdf", owner="ben")
    file_task = FileTask(
        "x", status=TaskStatus.COMPLETED, document_id="doc-new", filter_ids=("f1",)
    )
    await world.arrive("ana")
    assert "new" not in await world.sees("ana")
    await apply_collection_labels(UploadTask("t", 1, file_tasks={"x": file_task}), "ben")
    assert "new" in await world.sees("ana")


async def test_the_first_document_makes_the_filter_visible_as_a_library(world):
    world.library("f1", "New", owner="ben", query_data="{}", allowed_principals=None)
    world.answer("ana", {"New": "read"})
    await world.arrive("ana")
    world.chunk("new", "new.pdf", owner="ben")
    file_task = FileTask(
        "x", status=TaskStatus.COMPLETED, document_id="doc-new", filter_ids=("f1",)
    )
    await apply_collection_labels(UploadTask("t", 1, file_tasks={"x": file_task}), "ben")
    await world.arrive("ana")  # the cached answer is matched against the new library
    assert await world.sees("ana") == {"new"}
    assert await world.sees("ana", "knowledge_filters") == {"f1"}


async def test_a_new_acl_from_the_source_leaves_the_document_in_its_library(world):
    _library_world(world).answer("ana", {"Policies": "read"})
    await world.arrive("ana")
    unchanged = DocumentACL(allowed_users=[], allowed_groups=[], allowed_principals=[])
    assert not await should_update_acl("doc-c1", unchanged, world.engine)

    acl = DocumentACL(allowed_principals=["g:x:t:all", "collection:f2"])
    await update_document_acl("doc-c1", acl, world.engine, world.engine)
    assert world.engine.data["documents"]["c1"]["allowed_principals"] == [
        "g:x:t:all",
        "collection:f1",
    ]
    assert "c1" in await world.sees("ana")
