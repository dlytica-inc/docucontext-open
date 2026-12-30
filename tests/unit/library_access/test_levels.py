"""Contribute to add, manage to change or delete, and the owner always."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from api.documents import delete_documents_by_filename_core
from api.knowledge_filter import (
    CreateFilterBody,
    UpdateFilterBody,
    create_knowledge_filter,
    delete_knowledge_filter,
    update_knowledge_filter,
)
from api.v1.documents import DocumentMetadataV1Body, update_document_metadata_endpoint
from models.processors import TaskProcessor
from models.tasks import FileTask, TaskStatus, UploadTask
from services.collection_membership import validate_ingest_filter_ids
from services.knowledge_filter_service import KnowledgeFilterService
from services.library_access_service import LibraryAccessDenied
from services.task_service import TaskService

pytestmark = pytest.mark.asyncio


@pytest.fixture
def libraries(world, monkeypatch):
    monkeypatch.setattr(
        "auth.permission_dependencies.has_effective_permission", AsyncMock(return_value=True)
    )
    world.library("f1", "Policies")
    world.filters = KnowledgeFilterService(world)
    for level in ("read", "contribute", "manage"):
        world.answer(level, {"Policies": level})
    return world


async def _ingest(world, user, filter_id="f1"):
    refused = await validate_ingest_filter_ids(
        [filter_id],
        request=Mock(),
        user=user,
        rbac=Mock(),
        knowledge_filter_service=world.filters,
    )
    return refused.status_code if refused else 200


async def _update(world, user, filter_id="f1", **body):
    return await update_knowledge_filter(
        filter_id, UpdateFilterBody(**body), world.filters, world, user
    )


async def _delete(world, user, filename, own=True, anonymous=False):
    return await delete_documents_by_filename_core(
        filename, world, user.user_id, user.jwt_token, own, anonymous
    )


@pytest.mark.parametrize(
    ("who", "status"),
    [("read", 403), ("contribute", 200), ("manage", 200), ("stranger", 404), ("machine", 200)],
)
async def test_adding_documents_needs_contribute(libraries, who, status):
    assert await _ingest(libraries, await libraries.arrive(who)) == status


async def test_seeing_a_library_through_its_old_sharing_list_is_not_enough(libraries):
    libraries.library("f1", "Policies", allowed_users=["ben"])
    ben = await libraries.arrive("ben")
    assert await _ingest(libraries, ben) == 403
    assert (await _update(libraries, ben, name="Mine")).status_code == 403


@pytest.mark.parametrize(
    ("who", "status"), [("read", 403), ("contribute", 403), ("manage", 200), ("machine", 200)]
)
async def test_changing_and_deleting_a_library_needs_manage(libraries, who, status):
    user = await libraries.arrive(who)
    assert (await _update(libraries, user, description="New")).status_code == status
    row = libraries.engine.data["knowledge_filters"]["f1"]
    assert row["allowed_principals"] == ["collection:f1"]
    gone = await delete_knowledge_filter("f1", libraries.filters, libraries, user)
    assert gone.status_code == status
    assert ("f1" in libraries.engine.data["knowledge_filters"]) is (status != 200)


@pytest.mark.parametrize("who", ["manage", "machine"])
async def test_sharing_lists_are_kept_but_not_changed(libraries, who):
    libraries.library("f1", "Policies", allowed_users=["a", "b"])
    user = await libraries.arrive(who)
    same = await _update(libraries, user, allowedUsers=["b", "a"], allowedGroups=[])
    assert same.status_code == 200
    for change in ({"allowedUsers": ["a"]}, {"allowedGroups": ["all"]}):
        refused = await _update(libraries, user, **change)
        assert refused.status_code == 403
        assert "managed outside" in json.loads(refused.body)["error"]


async def _create(world, user, **body):
    return await create_knowledge_filter(
        CreateFilterBody(**{"queryData": {"filters": {}}, **body}), world.filters, world, user
    )


async def test_a_machine_the_service_does_not_know_runs_its_own_library(libraries):
    machine = await libraries.arrive("machine")
    made = await _create(libraries, machine, name="Manuals")
    assert made.status_code == 201
    filter_id = json.loads(made.body)["id"]
    labels = {"filters": {"labels": [f"collection:{filter_id}"]}}
    assert (await _update(libraries, machine, filter_id, queryData=labels)).status_code == 200
    assert await _ingest(libraries, machine, filter_id) == 200
    libraries.chunk("m1", "manual.pdf", filter_id)
    assert "m1" in await libraries.sees("machine")
    assert (await _delete(libraries, machine, "manual.pdf"))[1] == 200
    gone = await delete_knowledge_filter(filter_id, libraries.filters, libraries, machine)
    assert gone.status_code == 200


async def test_a_new_library_cannot_be_shared_or_take_a_name(libraries):
    ben = await libraries.arrive("ben")
    assert (await _create(libraries, ben, name="X", allowedUsers=["ana"])).status_code == 403
    # A second "Policies" would make the name ambiguous and close the first.
    assert (await _create(libraries, ben, name="Policies")).status_code == 409


async def test_a_filter_cannot_become_a_second_library_of_one_name(libraries):
    libraries.library("f9", "Policies", owner="ben", query_data='{"filters": {}}')
    ben = await libraries.arrive("ben")
    labels = {"filters": {"labels": ["collection:f9"]}}
    assert (await _update(libraries, ben, "f9", queryData=labels)).status_code == 409
    assert await _ingest(libraries, ben, "f9") == 409
    libraries.library("f8", "Other", owner="ben")
    assert (await _update(libraries, ben, "f8", name="Policies")).status_code == 409


async def test_a_filter_naming_another_librarys_label_opens_nothing(libraries):
    libraries.chunk("c1", "policy.pdf", "f1")
    ben = await libraries.arrive("ben")
    made = await _create(
        libraries, ben, name="Trick", queryData={"filters": {"labels": ["collection:f1"]}}
    )
    created = json.loads(made.body)["filter"]
    assert created["allowed_principals"] == [f"collection:{created['id']}"]
    libraries.answer("ben", {"Trick": "manage"})
    await libraries.arrive("ben")
    assert await libraries.sees("ben") == set()


async def test_without_the_setting_sharing_works_as_before(libraries, monkeypatch):
    monkeypatch.delenv("OPENRAG_LIBRARY_ACCESS_URL")
    libraries.library("f1", "Policies", allowed_users=["ben"])
    ben = libraries.person("ben")
    assert await _ingest(libraries, ben) == 200
    assert (await _update(libraries, ben, allowedUsers=["ben", "ana"])).status_code == 200
    assert (await _create(libraries, ben, name="Policies", allowedUsers=["x"])).status_code == 201


# --- deleting documents --------------------------------------------------------


async def test_managers_delete_anyones_document_and_readers_none(libraries):
    libraries.chunk("c1", "policy.pdf", "f1")
    for who in ("read", "contribute"):
        assert (await _delete(libraries, await libraries.arrive(who), "policy.pdf"))[1] == 403
    assert "c1" in libraries.engine.data["documents"]
    payload, status = await _delete(libraries, await libraries.arrive("manage"), "policy.pdf")
    assert (status, payload["deleted_chunks"]) == (200, 1)


async def test_contributing_a_document_is_not_the_right_to_take_it_out(libraries):
    libraries.chunk("c1", "mine.pdf", "f1", owner="contribute")
    payload, status = await _delete(libraries, await libraries.arrive("contribute"), "mine.pdf")
    assert status == 403
    assert "manage the library" in payload["error"]


async def test_the_same_name_elsewhere_is_left_alone(libraries):
    libraries.library("f2", "Board")
    libraries.chunk("c1", "a.pdf", "f1")
    libraries.chunk("c2", "a.pdf", "f1", "f2")
    libraries.chunk("c3", "a.pdf", "f2")
    libraries.chunk("c4", "a.pdf", owner="ben")
    libraries.chunk("c5", "a.pdf", owner="manage")
    libraries.chunk("c6", "a.pdf", "gone", owner="manage")
    assert (await _delete(libraries, await libraries.arrive("manage"), "a.pdf"))[1] == 200
    assert set(libraries.engine.data["documents"]) == {"c2", "c3", "c4"}


async def test_the_right_to_delete_shared_documents_stops_at_a_library(libraries):
    libraries.chunk("c1", "a.pdf", "f1", owner=None)
    user = await libraries.arrive("read")
    assert (await _delete(libraries, user, "a.pdf", anonymous=True))[1] == 403


# --- replacing and correcting -----------------------------------------------------


async def _replace(world, user, file_task, anonymous=False):
    processor = TaskProcessor()
    return await processor.resolve_duplicate_filename(
        "a.pdf",
        world.get_user_opensearch_client(user.user_id),
        replace=True,
        owner_user_id=user.user_id,
        allow_anonymous_delete=anonymous,
        file_task=file_task,
    )


async def test_a_document_cannot_be_replaced_in_a_library_its_owner_lost(libraries):
    libraries.chunk("c1", "a.pdf", "f1", owner="ana")
    ana = await libraries.arrive("ana")
    with pytest.raises(LibraryAccessDenied):
        await _replace(libraries, ana, FileTask("x"))
    assert "c1" in libraries.engine.data["documents"]


async def test_replacing_a_shared_document_of_a_library_needs_contribute(libraries):
    libraries.chunk("c1", "a.pdf", "f1", owner=None)
    with pytest.raises(LibraryAccessDenied):
        await _replace(libraries, await libraries.arrive("read"), FileTask("x"), anonymous=True)
    file_task = FileTask("x")
    done = await _replace(libraries, await libraries.arrive("contribute"), file_task, True)
    assert done == "replaced"
    assert file_task.filter_ids == ("f1",)  # the new copy stays in the library


async def test_a_long_task_keeps_the_access_it_started_with(libraries):
    libraries.chunk("c1", "a.pdf", "f1", owner="contribute")
    user = await libraries.arrive("contribute")
    tasks = TaskService()
    task_id = await tasks.create_custom_task(
        user.user_id, ["x"], SimpleNamespace(process_item=AsyncMock())
    )
    file_task = tasks.task_store[user.user_id][task_id].file_tasks["x"]
    libraries.service._current.clear()
    with pytest.raises(LibraryAccessDenied):
        await _replace(libraries, user, FileTask("y"))
    assert await _replace(libraries, user, file_task) == "replaced"


async def test_a_retry_asks_again(libraries):
    tasks = TaskService()
    file_task = FileTask("remote-id", status=TaskStatus.FAILED, filter_ids=("f1",))
    upload = UploadTask("t", 1, file_tasks={"remote-id": file_task})
    upload.status, upload.processor = TaskStatus.FAILED, SimpleNamespace()
    tasks.task_store["ana"] = {"t": upload}
    await libraries.arrive("ana")
    result = await tasks.retry_failed_files("ana", "t", retryable_only=False)
    assert result["retried"] == 0
    assert result["skipped"][0]["reason"] == "library_access_lost"


async def test_correcting_a_document_needs_contribute(libraries):
    body = DocumentMetadataV1Body(filename="a.pdf", metadata={"family": "x"})
    libraries.chunk("c1", "a.pdf", "f1", owner="read")
    refused = await update_document_metadata_endpoint(body, await libraries.arrive("read"))
    assert refused.status_code == 403
    libraries.chunk("c1", "a.pdf", "f1", owner="contribute")
    done = await update_document_metadata_endpoint(body, await libraries.arrive("contribute"))
    assert done.status_code == 200


async def test_an_original_is_read_with_the_library_and_added_with_contribute(
    libraries, monkeypatch
):
    from api.v1 import originals

    monkeypatch.setattr(originals, "get_index_name", lambda: "documents")
    store = SimpleNamespace(
        get=AsyncMock(
            return_value=SimpleNamespace(content=b"x", mimetype="text/plain", filename="a")
        ),
        ensure=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(originals, "get_original_store", lambda: store)
    doc_id = "a" * 64
    libraries.chunk("c1", "a.pdf", "f1", owner="read", document_id=doc_id)
    stranger, reader = await libraries.arrive("ana"), await libraries.arrive("contribute")
    assert (await originals.get_original(doc_id, libraries, stranger)).status_code == 404
    assert (await originals.get_original(doc_id, libraries, reader)).status_code == 200
    owner = await libraries.arrive("read")
    put = await originals.put_original(doc_id, Mock(), None, None, libraries, Mock(), owner)
    assert put.status_code == 403
    store.ensure.assert_not_awaited()


async def test_listing_and_chat_by_filter_stop_at_the_persons_libraries(libraries):
    from fastapi import HTTPException

    from api.v1._filter_resolution import resolve_filter_id
    from api.v1.files import get_all_files

    files = SimpleNamespace(list_files=AsyncMock(return_value={"files": []}))
    ana, reader = await libraries.arrive("ana"), await libraries.arrive("read")
    assert (await get_all_files("f1", files, libraries.filters, ana)).status_code == 404
    files.list_files.assert_not_awaited()
    assert (await get_all_files("f1", files, libraries.filters, reader)).status_code == 200
    with pytest.raises(HTTPException):
        await resolve_filter_id("f1", libraries.filters, "ana", ana.jwt_token)
    assert await resolve_filter_id("f1", libraries.filters, "read", reader.jwt_token)


@pytest.mark.parametrize("managed", [True, False])
async def test_the_settings_say_who_manages_access(libraries, monkeypatch, managed):
    from api.settings.endpoints import get_settings

    if not managed:
        monkeypatch.delenv("OPENRAG_LIBRARY_ACCESS_URL")
    rbac = SimpleNamespace(has_permission=AsyncMock(return_value=False))
    settings = await get_settings(
        request=Mock(), session_manager=Mock(), user=libraries.person("ana"), rbac=rbac
    )
    assert settings.library_access_managed is managed
