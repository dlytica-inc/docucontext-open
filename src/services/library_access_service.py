"""Libraries a person reaches, as told by an outside library access service.

A library is a saved knowledge filter used as a collection. With
``OPENRAG_LIBRARY_ACCESS_URL`` set, the engine asks that address, with the
person's own bearer token, which libraries they reach and at what level. The
answer becomes ``collection:<filter id>`` principals in the person's lookup row,
so OpenSearch's document-level security enforces it on every path that reads.

No answer means no access. Without the setting nothing here is used.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal
from weakref import WeakValueDictionary

import httpx
from cachetools import TTLCache

from services.collection_membership import (
    COLLECTION_LABEL_PREFIX,
    KNOWLEDGE_FILTERS_INDEX,
    LABELS_FIELD,
    _query_data,
    collection_label,
)
from session_manager import User
from utils.logging_config import get_logger

logger = get_logger(__name__)

READ, CONTRIBUTE, MANAGE = "read", "contribute", "manage"
_RANK = {READ: 1, CONTRIBUTE: 2, MANAGE: 3}

MANAGED_ELSEWHERE = (
    "Who can open a library is managed outside this application, so its sharing lists "
    "cannot be changed here"
)

# After a failure the service is left alone this long, so that an outage does not
# add a timeout to every request. Nobody has access meanwhile.
_FAILURE_PAUSE_SECONDS = 5
# How old "the grants of the current request" may be. Covers a slow upload.
_CURRENT_GRANTS_SECONDS = 300
_MAX_PEOPLE = 4096
_PAGE_SIZE = 1000


class LibraryAccessUnavailable(RuntimeError):
    """A person's library access could not be brought up to date."""


class LibraryAccessDenied(PermissionError):
    """The person may not do this to a library."""


@dataclass(frozen=True)
class LibraryAnswer:
    """What the service said about one person."""

    status: Literal["answered", "denied", "failed"]
    libraries: dict[str, str] = field(default_factory=dict)
    manages_all: bool = False


@dataclass(frozen=True)
class LibraryGrants:
    """Levels by filter id, for the libraries that exist here."""

    levels: dict[str, str] = field(default_factory=dict)

    def allows(self, filter_id: str, needed: str) -> bool:
        return _RANK.get(self.levels.get(filter_id, ""), 0) >= _RANK[needed]

    def at_least(self, needed: str) -> frozenset[str]:
        return frozenset(fid for fid in self.levels if self.allows(fid, needed))

    @property
    def principals(self) -> list[str]:
        return [collection_label(fid) for fid in sorted(self.levels)]


@dataclass(frozen=True)
class Library:
    id: str
    name: str
    owner: str | None


NO_GRANTS = LibraryGrants()
_FAILED = LibraryAnswer("failed")
_DENIED = LibraryAnswer("denied")


def is_library_access_managed() -> bool:
    from config.settings import get_library_access_url

    return bool(get_library_access_url())


def parse_answer(payload: Any) -> LibraryAnswer:
    """Read the service's JSON. Raises ValueError when it is not the agreed shape."""
    if not isinstance(payload, dict) or not isinstance(payload.get("libraries"), dict):
        raise ValueError("the answer has no `libraries` object")
    manages_all = payload.get("all_libraries")
    if manages_all not in (None, MANAGE):
        raise ValueError("`all_libraries` is neither null nor manage")
    libraries: dict[str, str] = {}
    for name, level in payload["libraries"].items():
        if not name or not isinstance(level, str) or level not in _RANK:
            logger.warning("Ignored a library with an unknown level", library=name)
            continue
        libraries[name] = level
    return LibraryAnswer("answered", libraries, manages_all == MANAGE)


def is_collection(filter_id: str, filter_doc: dict) -> bool:
    filters = _query_data(filter_doc).get("filters")
    labels = filters.get(LABELS_FIELD) if isinstance(filters, dict) else None
    return isinstance(labels, list) and collection_label(filter_id) in labels


async def load_libraries(client: Any) -> list[Library]:
    """Every filter used as a collection, read with the engine's own client."""
    from opensearchpy.exceptions import NotFoundError

    libraries: list[Library] = []
    after: list[Any] | None = None
    while True:
        body: dict[str, Any] = {
            "query": {"match_all": {}},
            "size": _PAGE_SIZE,
            "sort": [{"id": {"order": "asc"}}],
            "_source": ["name", "owner", "query_data"],
        }
        if after:
            body["search_after"] = after
        try:
            found = await client.search(index=KNOWLEDGE_FILTERS_INDEX, body=body)
        except NotFoundError:
            return []
        hits = (found.get("hits") or {}).get("hits") or []
        for hit in hits:
            source = hit.get("_source") or {}
            if is_collection(hit["_id"], source):
                libraries.append(
                    Library(hit["_id"], str(source.get("name") or ""), source.get("owner"))
                )
        after = hits[-1].get("sort") if hits else None
        if len(hits) < _PAGE_SIZE or not after:
            return libraries


def resolve_grants(answer: LibraryAnswer, libraries: Iterable[Library]) -> LibraryGrants:
    """Map the names in an answer to filters. A name two libraries share opens neither."""
    libraries = list(libraries)
    levels = {lib.id: MANAGE for lib in libraries} if answer.manages_all else {}
    count = Counter(lib.name for lib in libraries)
    ids = {lib.name: lib.id for lib in libraries}
    for name, level in answer.libraries.items():
        if count[name] != 1:
            logger.warning(
                "A library in the access answer matches no single library here",
                library=name,
                matches=count[name],
            )
            continue
        if _RANK[level] > _RANK.get(levels.get(ids[name], ""), 0):
            levels[ids[name]] = level
    return LibraryGrants(levels)


@dataclass
class _Entry:
    answer: LibraryAnswer
    expires: float
    grants: LibraryGrants | None = None


def _bearer(user: User) -> str | None:
    """The person's own token, or None when there is none to show for them."""
    from config.settings import is_no_auth_mode

    # An API key has no token of its own, and one we would mint is a credential
    # of this engine: it is never sent out.
    if user.provider == "api_key" or user.user_id == "anonymous" or is_no_auth_mode():
        return None
    scheme, _, token = (user.jwt_token or "").strip().partition(" ")
    if scheme.lower() == "bearer":
        return token.strip() or None
    # Session tokens come without a scheme. Anything else (Basic) is a password.
    return scheme if scheme and not token and scheme.lower() != "basic" else None


class LibraryAccessService:
    def __init__(self, transport: httpx.AsyncBaseTransport | None = None):
        self._transport = transport
        self._entries: TTLCache[tuple[str, str], _Entry] = self._new_cache()
        # The last answer the service gave for a person, for their API keys.
        self._answered: TTLCache[str, _Entry] = self._new_cache()
        self._current: TTLCache[str, LibraryGrants] = TTLCache(_MAX_PEOPLE, _CURRENT_GRANTS_SECONDS)
        self._locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = WeakValueDictionary()

    @staticmethod
    def _new_cache() -> TTLCache:
        from config.settings import LIBRARY_ACCESS_MAX_CACHE_TTL_SECONDS

        return TTLCache(_MAX_PEOPLE, LIBRARY_ACCESS_MAX_CACHE_TTL_SECONDS)

    async def _entry_for(self, user: User) -> _Entry:
        token = _bearer(user)
        if token is None:
            known = self._answered.get(user.user_id) if user.provider == "api_key" else None
            if known is not None and known.expires > time.monotonic():
                return known
            return _Entry(_DENIED, 0, NO_GRANTS)

        # Per token: an answer to one token says nothing about another.
        key = (user.user_id, hashlib.sha256(token.encode()).hexdigest())
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            entry = self._entries.get(key)
            if entry is not None and entry.expires > time.monotonic():
                return entry
            return await self._ask(user, token, key)

    async def _ask(self, user: User, token: str, key: tuple[str, str]) -> _Entry:
        from config.settings import get_library_access_cache_ttl_seconds

        ttl: float = get_library_access_cache_ttl_seconds()
        asked = time.monotonic()  # before the call: the answer is as old as the question
        answer = await self._fetch(token, user.user_id)
        if answer.status == "failed":
            asked, ttl = time.monotonic(), min(ttl, _FAILURE_PAUSE_SECONDS)
        entry = _Entry(answer, asked + ttl)
        if ttl > 0:
            self._entries[key] = entry
        if answer.status == "answered":
            self._answered[user.user_id] = entry
        else:
            self._answered.pop(user.user_id, None)
        return entry

    async def _fetch(self, token: str, user_id: str) -> LibraryAnswer:
        from config.settings import get_library_access_timeout_seconds, get_library_access_url

        try:
            async with (
                asyncio.timeout(get_library_access_timeout_seconds()),
                httpx.AsyncClient(
                    transport=self._transport,
                    timeout=get_library_access_timeout_seconds(),
                    follow_redirects=False,  # a redirect would carry the token elsewhere
                ) as client,
            ):
                response = await client.get(
                    get_library_access_url(),
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                )
            if response.status_code in (401, 403):
                return _DENIED
            if response.status_code != 200:
                raise ValueError(f"HTTP {response.status_code}")
            return parse_answer(response.json())
        except Exception as e:
            logger.warning(
                "The library access service gave no usable answer; treated as no access",
                user_id=user_id,
                error=str(e) or type(e).__name__,
            )
            return _FAILED

    async def answered_for(self, user: User) -> bool:
        """Whether the service knows this person (it answered 200 for their token)."""
        return (await self._entry_for(user)).answer.status == "answered"

    async def grants_for(self, user: User, client: Any) -> LibraryGrants:
        """What the person reaches now, and from here on in this request."""
        entry = await self._entry_for(user)
        grants = entry.grants
        if grants is None:
            answer = entry.answer
            grants = NO_GRANTS
            if answer.manages_all or answer.libraries:
                try:
                    grants = resolve_grants(answer, await load_libraries(client))
                    entry.grants = grants
                except Exception as e:
                    logger.warning(
                        "Could not read the libraries; treated as no access",
                        user_id=user.user_id,
                        error=str(e),
                    )
        self._current[user.user_id] = grants
        return grants

    def current_grants(self, user_id: str | None) -> LibraryGrants:
        """The grants found when this person's request came in (nobody's: none)."""
        return self._current.get(user_id or "") or NO_GRANTS

    def libraries_changed(self) -> None:
        """A library was made, renamed or removed: match the names again."""
        for entry in [*self._entries.values(), *self._answered.values()]:
            entry.grants = None


_service: LibraryAccessService | None = None


def get_library_access_service() -> LibraryAccessService:
    global _service
    if _service is None:
        _service = LibraryAccessService()
    return _service


def libraries_changed() -> None:
    if is_library_access_managed():
        get_library_access_service().libraries_changed()


def may(user_id: str | None, filter_id: str, filter_doc: dict, needed: str) -> bool:
    """Whether the person has this level. Whoever owns the filter always does."""
    if user_id and filter_doc.get("owner") == user_id:
        return True
    return get_library_access_service().current_grants(user_id).allows(filter_id, needed)


async def libraries_refused(
    client: Any,
    user_id: str | None,
    filter_ids: Iterable[str],
    needed: str,
    granted: frozenset[str] = frozenset(),
) -> list[str]:
    """Those of ``filter_ids`` the person lacks ``needed`` on. A deleted filter is no library.

    ``granted`` are ids already known to be allowed, for work that outlives its request.
    """
    from services.collection_membership import _load_filter

    refused = []
    for filter_id in dict.fromkeys(filter_ids):
        if filter_id in granted:
            continue
        filter_doc = await _load_filter(client, filter_id)
        if filter_doc is not None and not may(user_id, filter_id, filter_doc, needed):
            refused.append(filter_id)
    return refused


async def collection_ids(client: Any, index: str, query: dict) -> list[str]:
    """Libraries that the documents matching ``query`` belong to."""
    found = await client.search(
        index=index,
        body={
            "size": 0,
            "query": query,
            "aggs": {
                "labels": {
                    "terms": {
                        "field": LABELS_FIELD,
                        "include": f"{COLLECTION_LABEL_PREFIX}.*",
                        "size": 1000,
                    }
                }
            },
        },
    )
    buckets = ((found.get("aggregations") or {}).get("labels") or {}).get("buckets") or []
    return [str(b["key"]).removeprefix(COLLECTION_LABEL_PREFIX) for b in buckets]


async def name_is_taken(client: Any, name: str, filter_id: str) -> bool:
    """Whether another library has this name. Two of one name would both be closed."""
    return any(lib.name == name and lib.id != filter_id for lib in await load_libraries(client))


async def default_role_for(user: User) -> str | None:
    """The role of a person whose token has none: only when the service knows them."""
    from config.settings import get_library_access_default_role

    role = get_library_access_default_role()
    if not role or not is_library_access_managed():
        return None
    return role if await get_library_access_service().answered_for(user) else None
