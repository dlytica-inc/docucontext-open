"""connector_sync with ``filter_ids``: synced files join those saved filters (collections),
validated the same way as on upload."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.responses import JSONResponse

from api.connectors import ConnectorSyncBody, connector_sync


def _make_connection():
    connection = MagicMock()
    connection.connection_id = "conn-1"
    connection.is_active = True
    return connection


def _make_connector():
    connector = MagicMock()
    connector.authenticate = AsyncMock(return_value=True)
    connector.bucket_names = []
    connector.list_files = AsyncMock(
        return_value={
            "files": [
                {"id": "new-file-1", "modified_time": None},
                {"id": "changed-file-1", "modified_time": None},
            ],
            "next_page_token": None,
        }
    )
    return connector


def _service():
    connector_service = MagicMock()
    connector_service.connection_manager.list_connections = AsyncMock(
        return_value=[_make_connection()]
    )
    connector_service.get_connector = AsyncMock(return_value=_make_connector())
    connector_service.sync_specific_files = AsyncMock(side_effect=["task-new", "task-changed"])
    return connector_service


def _user():
    user = MagicMock()
    user.jwt_token = "token"
    user.user_id = "user-1"
    return user


async def _sync(body, connector_service, validate):
    with (
        patch("api.connectors.has_effective_permission", new=AsyncMock(return_value=True)),
        patch(
            "api.connectors.get_synced_file_ids_for_connector",
            new=AsyncMock(return_value=(["changed-file-1"], [], "connector_file_id")),
        ),
        patch(
            "api.connectors.get_synced_file_state_map",
            new=AsyncMock(return_value={"changed-file-1": 0.0}),
        ),
        patch(
            "api.connectors.classify_remote_file_change",
            side_effect=lambda fid, *_a, **_k: "new" if fid == "new-file-1" else "changed",
        ),
        patch("services.collection_membership.validate_ingest_filter_ids", new=validate),
    ):
        return await connector_sync(
            connector_type="ibm_cos",
            body=body,
            request=MagicMock(),
            connector_service=connector_service,
            session_manager=MagicMock(),
            user=_user(),
            session=AsyncMock(),
            rbac=MagicMock(),
            knowledge_filter_service=MagicMock(),
        )


@pytest.mark.asyncio
async def test_synced_files_join_the_requested_collections():
    service = _service()
    validate = AsyncMock(return_value=None)
    body = ConnectorSyncBody(bucket_filter=["bucket-a"], filter_ids=["lib-1", "lib-1", " "])
    response = await _sync(body, service, validate)
    assert response.status_code == 201
    assert validate.await_args.args[0] == ["lib-1"]
    assert [c.kwargs["filter_ids"] for c in service.sync_specific_files.await_args_list] == [
        ["lib-1"],
        ["lib-1"],
    ]


@pytest.mark.asyncio
async def test_a_rejected_collection_stops_the_sync():
    service = _service()
    refusal = JSONResponse({"error": "not allowed"}, status_code=403)
    response = await _sync(
        ConnectorSyncBody(bucket_filter=["bucket-a"], filter_ids=["theirs"]),
        service,
        AsyncMock(return_value=refusal),
    )
    assert response.status_code == 403
    service.sync_specific_files.assert_not_called()


@pytest.mark.asyncio
async def test_without_filter_ids_nothing_is_validated():
    service = _service()
    validate = AsyncMock()
    response = await _sync(ConnectorSyncBody(bucket_filter=["bucket-a"]), service, validate)
    assert response.status_code == 201
    validate.assert_not_called()
    assert all(not c.kwargs.get("filter_ids") for c in service.sync_specific_files.await_args_list)


@pytest.mark.asyncio
async def test_connector_service_hands_filter_ids_to_the_task():
    from connectors.service import ConnectorService

    svc = ConnectorService.__new__(ConnectorService)
    svc.task_service = MagicMock()
    svc.task_service.create_custom_task = AsyncMock(return_value="t1")
    svc.connection_manager = MagicMock()
    import inspect

    for name in ("sync_connector_files", "sync_specific_files"):
        params = inspect.signature(getattr(ConnectorService, name)).parameters
        assert params["filter_ids"].kind is inspect.Parameter.KEYWORD_ONLY


def _chosen(**kwargs):
    files = [{"id": "have-1", "name": "Have.pdf"}, {"id": "lack-1", "name": "Lack.pdf"}]
    return ConnectorSyncBody(connection_id="conn-1", selected_files=files, **kwargs)


async def _sync_chosen(body, service):
    duplicates = AsyncMock(
        return_value={
            "duplicate_count": 1,
            "duplicate_names": ["Have.pdf"],
            "non_duplicate_files": [{"id": "lack-1", "name": "Lack.pdf"}],
            "total_files": 2,
        }
    )
    with (
        patch("api.connectors._classify_connector_duplicates", new=duplicates),
        patch("api.documents._ensure_index_exists", new=AsyncMock()),
    ):
        response = await _sync(body, service, AsyncMock(return_value=None))
    assert response.status_code == 201
    return service.sync_specific_files.await_args.args[2]


@pytest.mark.asyncio
async def test_a_chosen_file_that_is_already_indexed_still_joins_the_collection():
    """Leaving it out here would index nothing new, but also never add it to the filter."""
    assert await _sync_chosen(_chosen(filter_ids=["lib-1"]), _service()) == ["have-1", "lack-1"]


@pytest.mark.asyncio
async def test_without_a_collection_an_indexed_file_is_left_out_as_before():
    assert await _sync_chosen(_chosen(), _service()) == ["lack-1"]
