"""
Public API v1 Files endpoints.

Provides a simple file listing over the ingested knowledge base
(GET /v1/files/get_all). Uses API-key authentication and calls FileService
(v1, offset pagination) directly.
"""

import json

from fastapi import Depends, Query
from fastapi.responses import JSONResponse

from dependencies import get_file_service, get_knowledge_filter_service, require_api_key_permission
from services.collection_membership import COLLECTION_LABEL_PREFIX, LABELS_FIELD
from session_manager import User
from utils.logging_config import get_logger

logger = get_logger(__name__)


def collection_labels(filter_doc: dict) -> list[str]:
    """The ``collection:<id>`` labels a saved filter matches, or [] if it is not a collection."""
    raw = filter_doc.get("query_data") or "{}"
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return []
    labels = ((data or {}).get("filters") or {}).get(LABELS_FIELD)
    if not isinstance(labels, list):
        return []
    return [x for x in labels if isinstance(x, str) and x.startswith(COLLECTION_LABEL_PREFIX)]


async def get_all_files(
    filter_id: str | None = Query(None),
    file_service=Depends(get_file_service),
    knowledge_filter_service=Depends(get_knowledge_filter_service),
    user: User = Depends(require_api_key_permission("knowledge:read:own")),
):
    """
    Return all ingested files, or with ``filter_id`` only the files in that collection.

    GET /v1/files/get_all
    """
    labels = None
    if filter_id:
        # Read as the caller: a filter they cannot see is "not found".
        found = await knowledge_filter_service.get_knowledge_filter(
            filter_id, user_id=user.user_id, jwt_token=user.jwt_token
        )
        if not found.get("success") or not found.get("filter"):
            return JSONResponse({"error": "Knowledge filter not found"}, status_code=404)
        labels = collection_labels(found["filter"])
        if not labels:
            return JSONResponse({"error": "Knowledge filter is not a collection"}, status_code=400)
    try:
        result = await file_service.list_files(
            user_id=user.user_id,
            jwt_token=user.jwt_token,
            page=1,
            page_size=500,
            labels=labels,
        )
        return JSONResponse(result)
    except Exception as e:
        logger.error("Failed to get all files (v1)", error=str(e))
        from utils.opensearch_utils import AUTH_ERROR_MESSAGE, is_opensearch_auth_error

        if is_opensearch_auth_error(e):
            return JSONResponse({"error": AUTH_ERROR_MESSAGE}, status_code=401)
        return JSONResponse({"error": "Failed to get files"}, status_code=500)
