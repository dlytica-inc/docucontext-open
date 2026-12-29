"""Deleting a document by filename removes its original once no chunk is left."""

import pytest

from api import documents
from api.documents import delete_documents_by_filename_core


class _Indices:
    async def refresh(self, *, index):
        return None


class Backend:
    """Backend client holding chunks; the user owns them all."""

    def __init__(self, chunks):
        self.chunks = dict(chunks)  # chunk id -> document id
        self.indices = _Indices()

    async def search(self, *, index, body, scroll=None, **_):
        query = body["query"]
        if "aggs" in body:
            ids = sorted(set(self.chunks.values()))
            return {"aggregations": {"ids": {"buckets": [{"key": i} for i in ids]}}}
        if query.get("term", {}).get("document_id"):
            left = [c for c, d in self.chunks.items() if d == query["term"]["document_id"]]
            return {"hits": {"hits": [{"_id": c} for c in left[:1]]}}
        return {"hits": {"hits": [{"_id": c} for c in self.chunks]}}

    async def bulk(self, *, body, refresh=False):
        items = []
        for action in body:
            self.chunks.pop(action["delete"]["_id"], None)
            items.append(
                {"delete": {"_id": action["delete"]["_id"], "result": "deleted", "status": 200}}
            )
        return {"errors": False, "items": items}


class Session:
    def __init__(self, client):
        self.client = client

    def get_user_opensearch_client(self, user_id, jwt_token):
        return self.client


class Store:
    def __init__(self):
        self.deleted = []

    async def delete(self, document_id):
        self.deleted.append(document_id)


@pytest.fixture
def store(monkeypatch):
    held = Store()
    monkeypatch.setattr("services.original_cleanup.get_original_store", lambda: held)
    monkeypatch.setattr("config.settings.get_index_name", lambda: "documents")
    return held


@pytest.mark.asyncio
async def test_the_original_goes_with_its_document(monkeypatch, store):
    backend = Backend({"c1": "doc-a", "c2": "doc-a"})
    monkeypatch.setattr("config.settings.clients.opensearch", backend)

    payload, status = await delete_documents_by_filename_core(
        filename="a.pdf", session_manager=Session(backend), user_id="u1", jwt_token="jwt"
    )

    assert status == 200 and payload["deleted_chunks"] == 2
    assert store.deleted == ["doc-a"]


@pytest.mark.asyncio
async def test_nothing_deleted_nothing_removed(monkeypatch, store):
    backend = Backend({})
    monkeypatch.setattr("config.settings.clients.opensearch", backend)

    _, status = await delete_documents_by_filename_core(
        filename="a.pdf", session_manager=Session(backend), user_id="u1", jwt_token="jwt"
    )

    assert status == 404
    assert store.deleted == []


@pytest.mark.asyncio
async def test_a_cleanup_failure_does_not_fail_the_delete(monkeypatch, store):
    backend = Backend({"c1": "doc-a"})
    monkeypatch.setattr("config.settings.clients.opensearch", backend)

    async def broken(*_, **__):
        raise RuntimeError("cleanup broke")

    monkeypatch.setattr(documents, "remove_originals_without_chunks", broken)

    payload, status = await delete_documents_by_filename_core(
        filename="a.pdf", session_manager=Session(backend), user_id="u1", jwt_token="jwt"
    )

    assert status == 200 and payload["success"] is True
