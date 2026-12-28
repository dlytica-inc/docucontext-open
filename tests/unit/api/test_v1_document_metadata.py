"""A document can be given its own date and details after it was indexed."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.v1 import documents as v1_documents
from config import settings
from session_manager import User


@pytest.fixture
def store(monkeypatch):
    client = MagicMock()
    client.update_by_query = AsyncMock(return_value={"total": 3, "version_conflicts": 0})
    monkeypatch.setattr(settings.clients, "opensearch", client)
    return client


@pytest.fixture
def api(store):
    app = FastAPI()
    app.add_api_route(
        "/v1/documents", v1_documents.update_document_metadata_endpoint, methods=["PATCH"]
    )
    dependency = v1_documents.update_document_metadata_endpoint.__defaults__[-1].dependency
    app.dependency_overrides[dependency] = lambda: User(user_id="u1", email="u@x", name="U")
    return TestClient(app)


def _sent(store):
    return store.update_by_query.await_args.kwargs["body"]


def test_only_the_callers_own_document_changes(api, store):
    r = api.patch(
        "/v1/documents",
        json={"filename": "a.pdf", "modified_time": "2024-05-01", "metadata": {"edition": 3}},
    )
    assert r.status_code == 200 and r.json()["updated_chunks"] == 3
    body = _sent(store)
    clauses = body["query"]["bool"]["filter"]
    assert {"term": {"owner": "u1"}} in clauses
    assert any("a.pdf" in str(c) for c in clauses)
    assert body["script"]["params"] == {
        "modified_time": "2024-05-01T00:00:00+00:00",
        "metadata": {"edition": "3"},
    }


def test_a_document_of_someone_else_is_not_found(api, store):
    store.update_by_query.return_value = {"total": 0}
    assert (
        api.patch("/v1/documents", json={"filename": "b", "metadata": {"a": "b"}}).status_code
        == 404
    )


def test_chunks_that_changed_meanwhile_are_tried_again(api, store):
    store.update_by_query.side_effect = [{"total": 3, "version_conflicts": 1}, {"total": 3}]
    assert (
        api.patch("/v1/documents", json={"filename": "a", "metadata": {"a": "b"}}).status_code
        == 200
    )
    assert store.update_by_query.await_count == 2


@pytest.mark.parametrize(
    "body",
    [
        {"filename": "", "metadata": {"a": "b"}},
        {"filename": "a", "modified_time": "last week"},
        {"filename": "a", "metadata": {"a.b": "c"}},
        {"filename": "a", "metadata": {"a": {"nested": 1}}},
        {"filename": "a", "metadata": {"a": "x" * 2001}},
        {"filename": "a", "metadata": {f"k{i}": 1 for i in range(51)}},
    ],
)
def test_what_does_not_fit_is_refused(api, store, body):
    assert api.patch("/v1/documents", json=body).status_code == 422
    store.update_by_query.assert_not_awaited()


def test_nothing_to_change_is_an_error(api):
    assert api.patch("/v1/documents", json={"filename": "a"}).status_code == 400
