"""An index with the document-level security of securityconfig/roles.yml, and a library access service."""

import copy
import json
from types import SimpleNamespace

import httpx
import pytest
from opensearchpy.exceptions import NotFoundError

from services import collection_membership, library_access_backfill, library_access_service
from services.dls_principal_service import DLSPrincipalService
from services.library_access_service import LibraryAccessService
from session_manager import User
from utils import acl_utils

URL = "https://access.example.com/me/libraries"
ROWS = "openrag_dls_principals"


def _values(doc, field):
    value = doc.get(field.removesuffix(".keyword"))
    return value if isinstance(value, list) else [] if value is None else [value]


class FakeIndex:
    """Enough of OpenSearch for the queries and scripts the engine sends."""

    def __init__(self):
        self.data: dict[str, dict[str, dict]] = {"documents": {}, "knowledge_filters": {}}
        self.fail_writes_to: set[str] = set()
        self.writes: list[tuple[str, str]] = []
        self.keyword_fields: set[tuple[str, str]] = set()
        self.indices = SimpleNamespace(
            exists=self._exists,
            create=self._create,
            refresh=self._nothing,
            get_mapping=self._get_mapping,
            put_mapping=self._put_mapping,
        )

    async def _nothing(self, **_):
        return {}

    async def _exists(self, index):
        return index in self.data

    async def _create(self, index, body):
        self.data[index] = {}

    async def _get_mapping(self, index):
        fields = {f: {"type": "keyword"} for i, f in self.keyword_fields if i == index}
        return {index: {"mappings": {"properties": {"principal_labels": {}, **fields}}}}

    async def _put_mapping(self, index, body):
        self.keyword_fields |= {(index, f) for f in body["properties"]}

    def matches(self, query, doc, doc_id=None):
        [(kind, arg)] = query.items()
        if kind == "match_all":
            return True
        if kind == "bool":
            parts = {
                k: v if isinstance(v, list) else [v]
                for k, v in arg.items()
                if k != "minimum_should_match"
            }
            return (
                all(self.matches(q, doc) for k in ("must", "filter") for q in parts.get(k, []))
                and not any(self.matches(q, doc) for q in parts.get("must_not", []))
                and (not parts.get("should") or any(self.matches(q, doc) for q in parts["should"]))
            )
        if kind == "exists":
            return bool(_values(doc, arg["field"]))
        [(field, wanted)] = arg.items()
        if kind == "term":
            return wanted in _values(doc, field)
        if kind == "terms":
            if isinstance(wanted, dict):
                row = self.data.get(wanted["index"], {}).get(wanted["id"], {})
                wanted = row.get(wanted["path"], [])
            return any(v in wanted for v in _values(doc, field))
        raise AssertionError(f"unsupported query {kind}")

    async def search(self, index, body, **_):
        if index not in self.data:
            raise NotFoundError(404, "index_not_found_exception", {})
        found = [(i, d) for i, d in self.data[index].items() if self.matches(body["query"], d)]
        if "sort" in body and "id" in body["sort"][0]:
            found.sort(key=lambda item: item[0])
            if after := body.get("search_after"):
                found = [(i, d) for i, d in found if i > after[0]]
        out = {
            "hits": {
                "hits": [
                    {"_id": i, "_source": copy.deepcopy(d), "sort": [i]}
                    for i, d in found[: body.get("size", 10)]
                ]
            }
        }
        if "aggs" in body:
            [(name, agg)] = body["aggs"].items()
            keys = {v for _, d in found for v in _values(d, agg["terms"]["field"])}
            if include := agg["terms"].get("include"):
                keys = {k for k in keys if k.startswith(include.removesuffix(".*"))}
            out["aggregations"] = {name: {"buckets": [{"key": k} for k in sorted(keys)]}}
        return out

    async def count(self, index, body):
        return {"count": sum(self.matches(body["query"], d) for d in self.data[index].values())}

    async def get(self, index, id):
        if id not in self.data.get(index, {}):
            raise NotFoundError(404, "not_found", {})
        return {
            "found": True,
            "_source": copy.deepcopy(self.data[index][id]),
            "_seq_no": 0,
            "_primary_term": 1,
        }

    def _write(self, index, id):
        if index in self.fail_writes_to:
            raise RuntimeError("blocked: index read-only")
        self.writes.append((index, id))

    async def index(self, index, id, body, **_):
        self._write(index, id)
        self.data.setdefault(index, {})[id] = copy.deepcopy(body)
        return {"result": "created"}

    async def update(self, index, id, body, **_):
        self._write(index, id)
        self.data[index][id].update(copy.deepcopy(body["doc"]))
        return {"result": "updated"}

    async def delete(self, index, id, **_):
        self._write(index, id)
        del self.data[index][id]
        return {"result": "deleted"}

    async def bulk(self, body, **_):
        for action in body:
            await self.delete(**{k.removeprefix("_"): v for k, v in action["delete"].items()})
        return {"items": [{"delete": {"result": "deleted"}} for _ in body]}

    async def update_by_query(self, index, body, **_):
        params, source = body["script"]["params"], body["script"]["source"]
        hits = [d for d in self.data[index].values() if self.matches(body["query"], d)]
        updated = 0
        for doc in hits:
            before = copy.deepcopy(doc)
            if source == collection_membership._ADD_LABELS_SCRIPT:
                for field in ("labels", "allowed_principals"):
                    held = _values(doc, field)
                    doc[field] = held + [x for x in params["labels"] if x not in held]
            elif source == acl_utils._SET_ACL_SCRIPT:
                kept = [
                    p for p in _values(doc, "allowed_principals") if p.startswith("collection:")
                ]
                doc.update(copy.deepcopy(params))
                doc["allowed_principals"] += [p for p in kept if p not in doc["allowed_principals"]]
            elif source == library_access_backfill._SET_OWNER_SCRIPT:
                doc.setdefault("owner", params["owner"])
            else:
                doc.setdefault("metadata", {}).update(params.get("metadata") or {})
            updated += doc != before
        return {"total": len(hits), "updated": updated, "version_conflicts": 0, "failures": []}


class PersonClient:
    """What OpenSearch shows one person: the ``dls`` of both roles, and no writes."""

    def __init__(self, engine: FakeIndex, name: str):
        self.engine = engine
        lookup = {"index": ROWS, "id": name, "path": "principals"}
        self.dls = [
            {"term": {"owner": name}},
            {"bool": {"must_not": {"exists": {"field": "owner"}}}},
            {"term": {"allowed_users": name}},
            {"terms": {"allowed_principals": lookup}},
        ]

    async def search(self, index, body, **kwargs):
        query = {"bool": {"filter": [body["query"]], "should": self.dls}}
        return await self.engine.search(index=index, body={**body, "query": query}, **kwargs)

    async def get(self, index, id):
        found = await self.engine.get(index=index, id=id)
        if not self.engine.matches({"bool": {"should": self.dls}}, found["_source"]):
            raise NotFoundError(404, "not_found", {})
        return found


class AccessService:
    """The outside service. ``answers`` is by token: a payload, a status, or an exception."""

    def __init__(self):
        self.answers: dict[str, object] = {}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.get(request.headers["authorization"].removeprefix("Bearer "), 401)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, json={})
        return httpx.Response(200, json=answer)


class World:
    def __init__(self, engine, access, service, dls):
        self.engine, self.access, self.service, self.dls = engine, access, service, dls

    def library(self, filter_id, name, owner="machine", **fields):
        label = f"collection:{filter_id}"
        self.engine.data["knowledge_filters"][filter_id] = {
            "id": filter_id,
            "name": name,
            "description": "",
            "owner": owner,
            "query_data": json.dumps({"filters": {"labels": [label]}}),
            "allowed_users": [],
            "allowed_groups": [],
            "allowed_principals": [label],
            "created_at": "2026-01-01",
            **fields,
        }
        return self.engine.data["knowledge_filters"][filter_id]

    def chunk(self, chunk_id, filename, *libraries, owner="machine", **fields):
        labels = [f"collection:{x}" for x in libraries]
        doc = {
            "document_id": f"doc-{chunk_id}",
            "filename": filename,
            "labels": labels,
            "allowed_principals": list(labels),
            **({"owner": owner} if owner else {}),
            **fields,
        }
        self.engine.data["documents"][chunk_id] = doc
        return doc

    def answer(self, name, libraries=None, all_libraries=None):
        self.access.answers[f"{name}-token"] = {
            "libraries": libraries or {},
            "all_libraries": all_libraries,
        }

    def person(self, name, **fields):
        return User(
            **{
                "user_id": name,
                "email": f"{name}@example.com",
                "name": name,
                "provider": "ibm_ams",
                "jwt_token": f"Bearer {name}-token",
                **fields,
            }
        )

    async def arrive(self, name, **fields):
        """A request of this person comes in."""
        user = self.person(name, **fields)
        await self.dls.refresh_user_principals(user)
        return user

    async def sees(self, name, index="documents"):
        found = await PersonClient(self.engine, name).search(
            index=index, body={"query": {"match_all": {}}, "size": 1000}
        )
        return {h["_id"] for h in found["hits"]["hits"]}

    def get_user_opensearch_client(self, user_id, jwt_token=None):  # as a session manager
        return PersonClient(self.engine, user_id)


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(value=1000.0)
    monkeypatch.setattr("time.monotonic", lambda: now.value)
    return now


@pytest.fixture
def unmanaged_world(monkeypatch):
    engine, access = FakeIndex(), AccessService()
    service = LibraryAccessService(transport=httpx.MockTransport(access))
    monkeypatch.delenv("OPENRAG_LIBRARY_ACCESS_URL", raising=False)
    monkeypatch.setattr(library_access_service, "_service", service)
    monkeypatch.setattr("config.settings.is_no_auth_mode", lambda: False)
    monkeypatch.setattr("config.settings.clients.opensearch", engine)
    monkeypatch.setattr("config.settings.get_index_name", lambda: "documents")
    dls = DLSPrincipalService(SimpleNamespace(), opensearch_client=engine, refresh_ttl_seconds=60)
    return World(engine, access, service, dls)


@pytest.fixture
def world(unmanaged_world, monkeypatch):
    monkeypatch.setenv("OPENRAG_LIBRARY_ACCESS_URL", URL)
    return unmanaged_world
