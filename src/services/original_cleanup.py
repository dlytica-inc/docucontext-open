"""Remove a document's original from object storage once the document is gone.

A document id can sit under more than one owner (the same file, uploaded twice),
so an original is removed only when no chunk carries its id any more. Cleaning up
is best effort and never fails the delete that triggered it: an object left behind
costs storage, an object removed too early loses a file.
"""

from __future__ import annotations

from typing import Any

from services.original_store import get_original_store
from utils.logging_config import get_logger

logger = get_logger(__name__)

_MAX_IDS = 1000


async def document_ids_for_filename(client: Any, index: str, filename: str) -> list[str]:
    """The document ids whose chunks carry this filename (ask before deleting them)."""
    try:
        found = await client.search(
            index=index,
            body={
                "query": {"term": {"filename": filename}},
                "size": 0,
                "aggs": {"ids": {"terms": {"field": "document_id", "size": _MAX_IDS}}},
            },
        )
    except Exception as error:
        logger.warning("Could not list a file's document ids", error=str(error))
        return []
    buckets = ((found.get("aggregations") or {}).get("ids") or {}).get("buckets") or []
    return [str(bucket["key"]) for bucket in buckets if bucket.get("key")]


async def _has_chunks(client: Any, index: str, document_id: str) -> bool:
    found = await client.search(
        index=index,
        body={"query": {"term": {"document_id": document_id}}, "size": 1, "_source": False},
    )
    return bool((found.get("hits") or {}).get("hits"))


async def remove_originals_without_chunks(
    client: Any, index: str, document_ids: list[str], store: Any = None
) -> int:
    """Delete the originals of these documents that have no chunk left. Returns how many."""
    store = store if store is not None else get_original_store()
    if store is None or not document_ids:
        return 0
    removed = 0
    for document_id in document_ids:
        try:
            if await _has_chunks(client, index, document_id):
                continue
            await store.delete(document_id)
            removed += 1
        except Exception as error:
            logger.warning(
                "Could not remove an original", document_id=document_id, error=str(error)
            )
    return removed


async def sweep_orphaned_originals(
    client: Any,
    index: str,
    store: Any = None,
    *,
    older_than_seconds: float = 3600,
    dry_run: bool = False,
) -> list[str]:
    """Remove originals whose document is no longer indexed. Returns their document ids.

    Deleting by filename cleans up after itself; this catches the rest (a file replaced
    by a new version gets a new id). An original is written before its chunks, so young
    objects are left alone.
    """
    store = store if store is not None else get_original_store()
    if store is None:
        return []
    orphans: list[str] = []
    for document_id, age in sorted((await store.stored_documents()).items()):
        if age < older_than_seconds or await _has_chunks(client, index, document_id):
            continue
        if not dry_run:
            await store.delete(document_id)
        orphans.append(document_id)
    return orphans
