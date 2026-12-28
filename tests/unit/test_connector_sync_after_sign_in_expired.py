"""A long connector sync outlives the sign-in it started with."""

import time
from types import SimpleNamespace

import jwt
import pytest

from models import processors
from services.collection_membership import build_own_document_chunks_query
from utils.opensearch_queries import build_owner_or_shared_filter


class Index:
    def __init__(self):
        self.bodies = []

    async def search(self, index=None, body=None, **kwargs):
        self.bodies.append(body)
        return {"hits": {"hits": [{"_id": "1"}]}}


def _token(expires_in: float) -> str:
    return "Bearer " + jwt.encode({"exp": int(time.time() + expires_in)}, "x" * 32, "HS256")


@pytest.fixture
def lookup(monkeypatch):
    writer, person = Index(), Index()
    monkeypatch.setattr(processors, "clients", SimpleNamespace(opensearch=writer))
    session = SimpleNamespace(get_user_opensearch_client=lambda user, token: person)

    def make(token):
        return processors._lookup_client(session, "user-1", token)

    return make, writer, person


@pytest.mark.asyncio
async def test_a_valid_sign_in_is_used_as_it_is(lookup):
    make, _, person = lookup
    assert make(_token(3600)) is person


@pytest.mark.parametrize("token", [None, "", "not-a-jwt"])
def test_a_token_whose_end_cannot_be_read_is_left_to_opensearch(lookup, token):
    make, _, person = lookup
    assert make(token) is person


@pytest.mark.asyncio
async def test_after_it_expired_lookups_see_own_and_shared_documents_only(lookup):
    make, writer, person = lookup
    client = make(_token(-5))
    query = {"term": {"document_id": "abc"}}
    await client.search(index="documents", body={"size": 1, "query": query})
    assert person.bodies == []
    assert writer.bodies == [
        {
            "size": 1,
            "query": {
                "bool": {"must": [query], "filter": [build_owner_or_shared_filter("user-1")]}
            },
        }
    ]


@pytest.mark.asyncio
async def test_a_search_without_a_query_is_limited_too(lookup):
    make, writer, _ = lookup
    await make(_token(-5)).search(index="documents", body={"size": 0})
    assert writer.bodies[0]["query"]["bool"]["filter"] == [build_owner_or_shared_filter("user-1")]


def test_the_limited_client_can_only_search(lookup):
    make, _, _ = lookup
    client = make(_token(-5))
    for name in ("delete", "update", "update_by_query", "bulk", "index"):
        assert not hasattr(client, name)


def test_a_connector_file_is_found_by_the_id_its_connector_gave_it():
    """Its chunks keep a hash as document_id and the connector's id beside it."""
    match = build_own_document_chunks_query("connector-id", "user-1")["bool"]["filter"][0]
    assert match == {
        "bool": {
            "should": [
                {"term": {"document_id": "connector-id"}},
                {"term": {"connector_file_id": "connector-id"}},
                {"term": {"connector_file_id.keyword": "connector-id"}},
            ],
            "minimum_should_match": 1,
        }
    }
