"""A connector may declare that its documents can be indexed for every signed-in user.

"Shared" indexes a file with no owner, which the document rules let everyone read. It used to
be wired to one connector type by name. A connector whose content is public to begin with (a
public website) declares SUPPORTS_SHARED_SYNC; a connection can still refuse, for example
when it holds a credential. The caller's knowledge:delete:anonymous permission is still needed.
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from api import connectors as connectors_api
from api.connectors import ConnectorSyncBody, connector_sync
from connectors import registry
from connectors.base import BaseConnector
from connectors.service import ConnectorService


class _PublicSite(BaseConnector):
    CONNECTOR_TYPE = "public_site"
    SUPPORTS_SHARED_SYNC = True


class _PrivateDrive(BaseConnector):
    CONNECTOR_TYPE = "private_drive"


@pytest.fixture
def classes(monkeypatch):
    monkeypatch.setattr(registry, "get_connector_classes", lambda: [_PublicSite, _PrivateDrive])


async def _sync(connector_type, monkeypatch, *, permitted=True):
    monkeypatch.setattr(
        connectors_api, "has_effective_permission", AsyncMock(return_value=permitted)
    )
    monkeypatch.setattr(connectors_api.TelemetryClient, "send_event", AsyncMock())
    monkeypatch.setattr(connectors_api, "is_plugin_connector_type", lambda _t: False)
    connector_service = MagicMock()
    connector_service.connection_manager.list_connections = AsyncMock(return_value=[])
    return await connector_sync(
        connector_type=connector_type,
        body=ConnectorSyncBody(shared=True),
        request=MagicMock(),
        connector_service=connector_service,
        session_manager=MagicMock(),
        user=MagicMock(jwt_token="token", user_id="user-1"),
        session=AsyncMock(),
        rbac=MagicMock(),
    )


def test_connectors_do_not_share_unless_they_say_so():
    assert BaseConnector.SUPPORTS_SHARED_SYNC is False


def test_capability_is_read_from_the_registered_class(classes):
    assert registry.supports_shared_sync("public_site") is True
    assert registry.supports_shared_sync("private_drive") is False
    assert registry.supports_shared_sync("nothing_registered") is False


def test_the_object_store_connector_keeps_its_shared_sync(classes):
    # served by a class that is not part of every build, so it is known by name
    assert registry.supports_shared_sync("ibm_cos") is True


@pytest.mark.asyncio
async def test_a_declaring_connector_gets_past_the_guard(classes, monkeypatch):
    response = await _sync("public_site", monkeypatch)
    # 404 is "no active connections": the guard let it through
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_a_connector_that_does_not_declare_it_is_refused(classes, monkeypatch):
    response = await _sync("private_drive", monkeypatch)
    assert response.status_code == 400
    assert "private_drive" in json.loads(response.body)["error"]


@pytest.mark.asyncio
async def test_declaring_does_not_replace_the_permission(classes, monkeypatch):
    response = await _sync("public_site", monkeypatch, permitted=False)
    assert response.status_code == 403
    assert "knowledge:delete:anonymous" in json.loads(response.body)["error"]


def _connection(allows):
    connector = MagicMock()
    connector.is_authenticated = True
    connector.CONNECTOR_TYPE = "public_site"
    connector.allows_shared_sync = MagicMock(return_value=allows)
    return connector


def _service(connector):
    service = ConnectorService(task_service=MagicMock(), session_manager=MagicMock())
    service.get_connector = AsyncMock(return_value=connector)
    service._get_effective_sync_jwt = AsyncMock(return_value="token")
    return service


def test_a_connection_follows_its_class_by_default():
    assert _PublicSite.allows_shared_sync(MagicMock(SUPPORTS_SHARED_SYNC=True)) is True
    assert _PrivateDrive.allows_shared_sync(MagicMock(SUPPORTS_SHARED_SYNC=False)) is False


@pytest.mark.asyncio
async def test_selected_files_sync_asks_the_connection():
    service = _service(_connection(allows=False))
    with pytest.raises(ValueError, match="shared"):
        await service.sync_specific_files(
            "conn-1", "user-1", ["f1"], shared=True, allow_anonymous_delete=True
        )


@pytest.mark.asyncio
async def test_selected_files_sync_goes_on_when_the_connection_allows():
    service = _service(_connection(allows=True))
    # past the shared check, the next refusal is the empty selection
    with pytest.raises(ValueError, match="No file IDs"):
        await service.sync_specific_files(
            "conn-1", "user-1", [], shared=True, allow_anonymous_delete=True
        )


@pytest.mark.asyncio
async def test_connection_sync_asks_the_connection():
    service = _service(_connection(allows=False))
    with pytest.raises(ValueError, match="shared"):
        await service.sync_connector_files(
            "conn-1", "user-1", shared=True, allow_anonymous_delete=True
        )
