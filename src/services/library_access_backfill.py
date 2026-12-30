"""Open existing libraries to a library access service.

Libraries made before their documents carried the access principal get it here,
on the filter and on every chunk. Running it again changes nothing more.

A document without an owner is visible to everyone who is signed in, whatever
library it is in. ``assign_owner`` gives the ownerless documents of one named
library an owner, which closes it. It never happens unless asked for.
"""

from __future__ import annotations

from typing import Any

from services.collection_membership import (
    _ADD_LABELS_SCRIPT,
    _MAX_WRITE_ATTEMPTS,
    KNOWLEDGE_FILTERS_INDEX,
    LABELS_FIELD,
    _ensure_filter_condition,
    _load_filter,
    collection_label,
    ensure_access_fields,
)
from services.library_access_service import Library, libraries_changed, load_libraries
from utils.logging_config import get_logger

logger = get_logger(__name__)

_WRITE_TIMEOUT_SECONDS = 600
_NO_OWNER = {"bool": {"must_not": {"exists": {"field": "owner"}}}}
_SET_OWNER_SCRIPT = """
if (ctx._source.owner == null) { ctx._source.owner = params.owner; }
else { ctx.op = 'noop'; }
"""


def _missing_principal(label: str) -> dict:
    return {
        "bool": {
            "filter": [{"term": {LABELS_FIELD: label}}],
            "must_not": [{"term": {"allowed_principals": label}}],
        }
    }


def _ownerless(label: str) -> dict:
    return {"bool": {"filter": [{"term": {LABELS_FIELD: label}}, _NO_OWNER]}}


async def _count(client: Any, index: str, query: dict) -> int:
    return int((await client.count(index=index, body={"query": query})).get("count") or 0)


async def _update(client: Any, index: str, query: dict, source: str, params: dict) -> int:
    updated = 0
    for _ in range(_MAX_WRITE_ATTEMPTS):
        done = await client.update_by_query(
            index=index,
            body={
                "query": query,
                "script": {"lang": "painless", "source": source, "params": params},
            },
            refresh=True,
            conflicts="proceed",
            request_timeout=_WRITE_TIMEOUT_SECONDS,
        )
        updated += int(done.get("updated") or 0)
        if done.get("failures"):
            raise RuntimeError(f"update_by_query reported {len(done['failures'])} failure(s)")
        if not done.get("version_conflicts"):
            return updated
    raise RuntimeError("Some chunks kept changing; run the backfill again")


def _select(libraries: list[Library], library: str | None) -> list[Library]:
    if library is None:
        return libraries
    chosen = [lib for lib in libraries if lib.id == library] or [
        lib for lib in libraries if lib.name == library
    ]
    if not chosen:
        raise ValueError("No library has this name or id")
    if len(chosen) > 1:
        raise ValueError("Several libraries have this name; give the id")
    return chosen


async def run_library_access_backfill(
    client: Any,
    index: str,
    *,
    dry_run: bool = True,
    library: str | None = None,
    assign_owner: str | None = None,
) -> dict[str, Any]:
    """Count, or with ``dry_run=False`` make, the changes. Raises ValueError on bad input."""
    owner = (assign_owner or "").strip()
    if assign_owner is not None and not owner:
        raise ValueError("`assign_owner` is empty")
    if owner and not library:
        raise ValueError("`assign_owner` needs `library`: ownership is given one at a time")

    chosen = _select(await load_libraries(client), library)
    if not dry_run:
        await ensure_access_fields(client, index)

    report: list[dict[str, Any]] = []
    for lib in chosen:
        label = collection_label(lib.id)
        filter_doc = await _load_filter(client, lib.id) or {}
        row: dict[str, Any] = {
            "id": lib.id,
            "name": lib.name,
            "filter_to_update": label not in (filter_doc.get("allowed_principals") or []),
            "chunks_to_update": await _count(client, index, _missing_principal(label)),
            "chunks_without_owner": await _count(client, index, _ownerless(label)),
            "filter_without_owner": not lib.owner,
        }
        if not dry_run:
            await _ensure_filter_condition(client, lib.id)
            row["chunks_updated"] = await _update(
                client, index, _missing_principal(label), _ADD_LABELS_SCRIPT, {"labels": [label]}
            )
            if owner:
                row["chunks_given_owner"] = await _update(
                    client, index, _ownerless(label), _SET_OWNER_SCRIPT, {"owner": owner}
                )
                if not lib.owner:
                    await client.update(
                        index=KNOWLEDGE_FILTERS_INDEX,
                        id=lib.id,
                        body={"doc": {"owner": owner}},
                        refresh="wait_for",
                    )
        report.append(row)

    if not dry_run:
        from services.search_cache import invalidate_corpus_caches

        invalidate_corpus_caches()
        libraries_changed()
    logger.info(
        "Library access backfill",
        dry_run=dry_run,
        libraries=len(report),
        chunks_to_update=sum(r["chunks_to_update"] for r in report),
        assigned_owner=bool(owner),
    )
    return {"dry_run": dry_run, "assign_owner": owner or None, "libraries": report}
