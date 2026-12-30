"""
Public API v1: a document's original file.

GET /v1/documents/{document_id}/original   the file that was ingested
PUT /v1/documents/{document_id}/original   add one to a document that has none

Originals live in object storage (services.original_store). A caller reaches an
original only through a document they can see: visibility is checked with the
caller's own OpenSearch client, so document-level security decides.
"""

from urllib.parse import quote

from fastapi import Depends, Query, Request
from fastapi.responses import JSONResponse, Response

from config.settings import OPENRAG_MAX_UPLOAD_MB, clients, get_index_name
from dependencies import (
    get_rbac_service,
    get_session_manager,
    has_effective_permission,
    require_api_key_permission,
)
from services.collection_membership import COLLECTION_LABEL_PREFIX
from services.library_access_service import (
    CONTRIBUTE,
    is_library_access_managed,
    libraries_refused,
)
from services.original_store import _DOCUMENT_ID, get_original_store
from session_manager import User
from utils.logging_config import get_logger

logger = get_logger(__name__)

MAX_ORIGINAL_BYTES = OPENRAG_MAX_UPLOAD_MB * 1024 * 1024

# Types a browser may show in place. Anything else (HTML, Markdown, SVG, office
# files) is sent as a download, so a stored file never runs as a page of ours.
_INLINE_TYPES = frozenset({"application/pdf", "image/png", "image/jpeg", "text/plain"})

_NOT_FOUND = {"error": "Original not found"}


async def _visible_source(document_id: str, session_manager, user: User) -> dict | None:
    """One passage's fields if the caller can see the document, else None."""
    client = session_manager.get_user_opensearch_client(user.user_id, user.jwt_token)
    found = await client.search(
        index=get_index_name(),
        body={
            "query": {"term": {"document_id": document_id}},
            "size": 1,
            "_source": ["owner", "filename", "mimetype", "source_url", "labels"],
        },
    )
    hits = (found.get("hits") or {}).get("hits") or []
    if not hits:
        return None
    return hits[0].get("_source") or {}


def _disposition(filename: str, mimetype: str) -> str:
    kind = "inline" if mimetype.split(";")[0].strip().lower() in _INLINE_TYPES else "attachment"
    return f"{kind}; filename*=UTF-8''{quote(filename, safe='')}"


async def get_original(
    document_id: str,
    session_manager=Depends(get_session_manager),
    user: User = Depends(require_api_key_permission("knowledge:read:own")),
):
    """Return the file a document was ingested from. GET /v1/documents/{document_id}/original"""
    if not _DOCUMENT_ID.fullmatch(document_id or ""):
        return JSONResponse(_NOT_FOUND, status_code=404)
    try:
        if await _visible_source(document_id, session_manager, user) is None:
            return JSONResponse(_NOT_FOUND, status_code=404)
        store = get_original_store()
        original = await store.get(document_id) if store is not None else None
    except Exception as e:
        logger.error("Could not read an original", document_id=document_id, error=str(e))
        from utils.opensearch_utils import AUTH_ERROR_MESSAGE, is_opensearch_auth_error

        if is_opensearch_auth_error(e):
            return JSONResponse({"error": AUTH_ERROR_MESSAGE}, status_code=401)
        return JSONResponse({"error": "Failed to read the original"}, status_code=500)
    if original is None:
        return JSONResponse(_NOT_FOUND, status_code=404)
    return Response(
        content=original.content,
        media_type=original.mimetype,
        headers={
            "Content-Disposition": _disposition(original.filename, original.mimetype),
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox",
            "Cache-Control": "private, no-store",
        },
    )


async def _read_capped(request: Request) -> bytes | None:
    """The request body, or None once it passes the upload limit."""
    parts: list[bytes] = []
    size = 0
    async for part in request.stream():
        size += len(part)
        if size > MAX_ORIGINAL_BYTES:
            return None
        parts.append(part)
    return b"".join(parts)


async def put_original(
    document_id: str,
    request: Request,
    filename: str | None = Query(None, max_length=1000),
    source_url: str | None = Query(None, max_length=2000),
    session_manager=Depends(get_session_manager),
    rbac=Depends(get_rbac_service),
    user: User = Depends(require_api_key_permission("knowledge:upload")),
):
    """Add the original of a document that has none. PUT /v1/documents/{document_id}/original

    For documents ingested before object storage was configured. The body is
    the file; ``Content-Type`` is its type. Only the document's owner may add
    it, or for a shared document someone who may replace shared documents. An
    original that exists is never replaced (409).
    """
    if not _DOCUMENT_ID.fullmatch(document_id or ""):
        return JSONResponse({"error": "Document not found"}, status_code=404)
    store = get_original_store()
    if store is None:
        return JSONResponse({"error": "Object storage is not configured"}, status_code=503)
    try:
        source = await _visible_source(document_id, session_manager, user)
        if source is None:
            return JSONResponse({"error": "Document not found"}, status_code=404)
        owner = source.get("owner")
        if owner:
            allowed = owner == user.user_id
        else:
            allowed = await has_effective_permission(
                request, user, rbac, "knowledge:delete:anonymous"
            )
        if allowed and is_library_access_managed():
            allowed = not await libraries_refused(
                clients.opensearch,
                user.user_id,
                [
                    label.removeprefix(COLLECTION_LABEL_PREFIX)
                    for label in source.get("labels") or []
                    if label.startswith(COLLECTION_LABEL_PREFIX)
                ],
                CONTRIBUTE,
            )
        if not allowed:
            return JSONResponse({"error": "Access denied"}, status_code=403)

        content = await _read_capped(request)
        if content is None:
            return JSONResponse({"error": "The file is too large"}, status_code=413)
        if not content:
            return JSONResponse({"error": "The request has no file"}, status_code=400)

        mimetype = (request.headers.get("content-type") or "").split(";")[0].strip()
        written = await store.ensure(
            document_id,
            content,
            filename=filename or source.get("filename") or document_id,
            mimetype=mimetype or source.get("mimetype") or "application/octet-stream",
            source_url=source_url or source.get("source_url"),
        )
    except Exception as e:
        logger.error("Could not store an original", document_id=document_id, error=str(e))
        from utils.opensearch_utils import AUTH_ERROR_MESSAGE, is_opensearch_auth_error

        if is_opensearch_auth_error(e):
            return JSONResponse({"error": AUTH_ERROR_MESSAGE}, status_code=401)
        return JSONResponse({"error": "Failed to store the original"}, status_code=500)
    if not written:
        return JSONResponse({"error": "This document already has its original"}, status_code=409)
    return JSONResponse(
        {"success": True, "document_id": document_id, "bytes": len(content)}, status_code=201
    )
