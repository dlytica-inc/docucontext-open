"""GET and PUT /v1/documents/{document_id}/original.

A caller reads an original only if they can see a passage of that document,
checked with their own OpenSearch client. PUT adds an original a document does
not have yet (documents ingested before object storage was configured); it
never replaces one.
"""

import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import params as fastapi_params

from api.v1 import originals
from services.original_store import StoredOriginal

DOC = "8Nxum_zUkSVomAAVle97VdjO"


class FakeStore:
    def __init__(self, held=None):
        self.held = dict(held or {})

    async def get(self, document_id):
        return self.held.get(document_id)

    async def ensure(self, document_id, content, *, filename, mimetype, source_url=None):
        if document_id in self.held:
            return False
        self.held[document_id] = StoredOriginal(content, filename, mimetype, source_url or "")
        return True

    def uri_for(self, document_id):
        return f"s3://b/p/{document_id}/original"


def _session(hits):
    client = AsyncMock()
    client.search.return_value = {"hits": {"hits": hits}}
    manager = MagicMock()
    manager.get_user_opensearch_client.return_value = client
    return manager, client


USER = SimpleNamespace(user_id="u1", db_user_id=None, jwt_token="jwt")
PDF = StoredOriginal(b"%PDF-1.7", "Circular ७.pdf", "application/pdf", "")


def _request(body=b"", content_type="application/pdf"):
    request = MagicMock()
    request.headers = {"content-type": content_type}

    async def stream():
        yield body

    request.stream = stream
    return request


def _permission(fn):
    dependency = inspect.signature(fn).parameters["user"].default
    assert isinstance(dependency, fastapi_params.Depends)
    return [cell.cell_contents for cell in dependency.dependency.__closure__]


def test_permissions():
    assert _permission(originals.get_original) == ["knowledge:read:own"]
    assert _permission(originals.put_original) == ["knowledge:upload"]


@pytest.mark.asyncio
async def test_a_visible_document_returns_its_file(monkeypatch):
    monkeypatch.setattr(originals, "get_original_store", lambda: FakeStore({DOC: PDF}))
    manager, client = _session([{"_source": {"filename": "x.pdf"}}])

    response = await originals.get_original(DOC, session_manager=manager, user=USER)

    assert response.status_code == 200
    assert response.body == b"%PDF-1.7"
    assert response.media_type == "application/pdf"
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("inline;")
    assert "filename*=UTF-8''Circular%20%E0%A5%AD.pdf" in disposition
    assert response.headers["x-content-type-options"] == "nosniff"
    manager.get_user_opensearch_client.assert_called_once_with("u1", "jwt")
    assert client.search.await_args.kwargs["body"]["query"] == {"term": {"document_id": DOC}}


@pytest.mark.asyncio
async def test_a_page_or_markdown_is_never_rendered_in_place(monkeypatch):
    held = {DOC: StoredOriginal(b"<script>", "a.html", "text/html", "")}
    monkeypatch.setattr(originals, "get_original_store", lambda: FakeStore(held))
    manager, _ = _session([{"_source": {}}])

    response = await originals.get_original(DOC, session_manager=manager, user=USER)

    assert response.headers["content-disposition"].startswith("attachment;")


@pytest.mark.asyncio
async def test_a_document_the_caller_cannot_see_is_not_found(monkeypatch):
    store = FakeStore({DOC: PDF})
    monkeypatch.setattr(originals, "get_original_store", lambda: store)
    manager, _ = _session([])

    response = await originals.get_original(DOC, session_manager=manager, user=USER)

    assert response.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [{}, None])
async def test_no_original_or_no_storage_is_not_found(monkeypatch, held):
    store = None if held is None else FakeStore(held)
    monkeypatch.setattr(originals, "get_original_store", lambda: store)
    manager, _ = _session([{"_source": {}}])

    response = await originals.get_original(DOC, session_manager=manager, user=USER)

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_an_id_that_could_name_another_object_is_refused(monkeypatch):
    monkeypatch.setattr(originals, "get_original_store", lambda: FakeStore())
    manager, client = _session([{"_source": {}}])

    response = await originals.get_original("../x", session_manager=manager, user=USER)

    assert response.status_code == 404
    client.search.assert_not_awaited()


async def _put(monkeypatch, store, hits, *, anonymous=False, body=b"%PDF-1.7", **kwargs):
    monkeypatch.setattr(originals, "get_original_store", lambda: store)
    monkeypatch.setattr(originals, "has_effective_permission", AsyncMock(return_value=anonymous))
    manager, _ = _session(hits)
    return await originals.put_original(
        DOC,
        _request(body),
        filename=kwargs.get("filename"),
        source_url=kwargs.get("source_url"),
        session_manager=manager,
        rbac=MagicMock(),
        user=USER,
    )


@pytest.mark.asyncio
async def test_the_owner_adds_a_missing_original(monkeypatch):
    store = FakeStore()
    hits = [{"_source": {"owner": "u1", "filename": "indexed name.pdf"}}]

    response = await _put(monkeypatch, store, hits, source_url="https://www.nrb.org.np/a.pdf")

    assert response.status_code == 201
    assert store.held[DOC] == StoredOriginal(
        b"%PDF-1.7", "indexed name.pdf", "application/pdf", "https://www.nrb.org.np/a.pdf"
    )


@pytest.mark.asyncio
async def test_an_original_is_never_replaced(monkeypatch):
    store = FakeStore({DOC: PDF})

    response = await _put(monkeypatch, store, [{"_source": {"owner": "u1"}}], body=b"other")

    assert response.status_code == 409
    assert store.held[DOC] is PDF


@pytest.mark.asyncio
async def test_someone_elses_document_is_refused(monkeypatch):
    store = FakeStore()

    response = await _put(monkeypatch, store, [{"_source": {"owner": "u2"}}], anonymous=True)

    assert response.status_code == 403
    assert store.held == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(("anonymous", "status"), [(True, 201), (False, 403)])
async def test_a_shared_document_needs_the_shared_documents_permission(
    monkeypatch, anonymous, status
):
    response = await _put(monkeypatch, FakeStore(), [{"_source": {}}], anonymous=anonymous)

    assert response.status_code == status


@pytest.mark.asyncio
async def test_an_empty_or_oversized_body_is_refused(monkeypatch):
    hits = [{"_source": {"owner": "u1"}}]
    assert (await _put(monkeypatch, FakeStore(), hits, body=b"")).status_code == 400
    monkeypatch.setattr(originals, "MAX_ORIGINAL_BYTES", 4)
    assert (await _put(monkeypatch, FakeStore(), hits, body=b"12345")).status_code == 413


@pytest.mark.asyncio
async def test_put_without_storage_says_so(monkeypatch):
    response = await _put(monkeypatch, None, [{"_source": {"owner": "u1"}}])

    assert response.status_code == 503
