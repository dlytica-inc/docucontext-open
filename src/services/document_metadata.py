"""Set the date and details of a document that is already indexed."""

from __future__ import annotations

from typing import Any

from services.collection_membership import _own_filename_query

_SCRIPT = """
if (params.modified_time != null) { ctx._source.modified_time = params.modified_time; }
if (params.metadata != null) {
  if (!(ctx._source.metadata instanceof Map)) { ctx._source.metadata = new HashMap(); }
  ctx._source.metadata.putAll(params.metadata);
}
"""
_ATTEMPTS = 3


async def _require_contribute(client: Any, index: str, filename: str, user_id: str) -> None:
    """A document in a library is corrected only by someone who may add to that library."""
    from services.library_access_service import (
        CONTRIBUTE,
        LibraryAccessDenied,
        collection_ids,
        is_library_access_managed,
        libraries_refused,
    )

    if not is_library_access_managed():
        return
    ids = await collection_ids(client, index, _own_filename_query(filename, user_id))
    if await libraries_refused(client, user_id, ids, CONTRIBUTE):
        raise LibraryAccessDenied("This document is in a library you cannot change")


async def set_document_metadata(
    filename: str,
    user_id: str,
    *,
    modified_time: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> int:
    """Update every chunk of the caller's own document; the number found, 0 if there is none."""
    from config.settings import clients, get_index_name
    from services.search_cache import invalidate_corpus_caches

    if clients.opensearch is None:
        raise RuntimeError("Backend OpenSearch write client is unavailable")
    await _require_contribute(clients.opensearch, get_index_name(), filename, user_id)
    for _ in range(_ATTEMPTS):
        done = await clients.opensearch.update_by_query(
            index=get_index_name(),
            body={
                "query": _own_filename_query(filename, user_id),
                "script": {
                    "lang": "painless",
                    "source": _SCRIPT,
                    "params": {"modified_time": modified_time, "metadata": metadata},
                },
            },
            refresh=True,
            conflicts="proceed",
        )
        if done.get("failures"):
            raise RuntimeError(f"update_by_query reported {len(done['failures'])} failure(s)")
        if not done.get("version_conflicts"):  # running it again is harmless
            invalidate_corpus_caches()
            return int(done.get("total") or 0)
    raise RuntimeError("Some chunks kept changing while the document was updated")
