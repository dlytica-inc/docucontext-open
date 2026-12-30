from fastapi import Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from dependencies import (
    get_current_user,
    get_rbac_service,
    get_session_manager,
    has_effective_permission,
    require_any_permission,
)
from services.original_cleanup import document_ids_for_filename, remove_originals_without_chunks
from session_manager import User
from utils.logging_config import get_logger

logger = get_logger(__name__)

require_document_delete_permission = require_any_permission(
    ("knowledge:delete:own", "knowledge:delete:anonymous")
)


class DeleteDocumentBody(BaseModel):
    filename: str


async def delete_documents_by_filename_core(
    filename: str,
    session_manager,
    user_id: str,
    jwt_token: str | None,
    can_delete_own: bool = True,
    can_delete_anonymous: bool = False,
):
    """Shared delete-by-filename logic for v1 and non-v1 endpoints."""
    from config.settings import get_index_name
    from utils.opensearch_delete import (
        bulk_delete_document_ids,
        collect_visible_document_ids,
    )
    from utils.opensearch_queries import (
        build_anonymous_filename_query,
        build_filename_query,
        build_owned_filename_query,
        build_replace_filename_query,
    )

    normalized_filename = (filename or "").strip()
    if not normalized_filename:
        return (
            {
                "success": False,
                "deleted_chunks": 0,
                "filename": normalized_filename,
                "message": None,
                "error": "Filename is required",
            },
            400,
        )

    try:
        index_name = get_index_name()
        from config.settings import clients
        from services.library_access_service import is_library_access_managed

        write_client = clients.opensearch
        in_closed_library = False

        if is_library_access_managed() and (can_delete_own or can_delete_anonymous):
            document_ids, in_closed_library = await _deletable_with_libraries(
                write_client,
                index_name,
                normalized_filename,
                user_id,
                own=can_delete_own,
                ownerless=can_delete_anonymous,
            )
        elif can_delete_own and can_delete_anonymous:
            if write_client is None:
                raise RuntimeError("Backend OpenSearch client is unavailable")
            document_ids = await collect_visible_document_ids(
                write_client,
                index=index_name,
                query=build_replace_filename_query(normalized_filename, user_id),
            )
        elif can_delete_anonymous:
            if write_client is None:
                raise RuntimeError("Backend OpenSearch client is unavailable")
            document_ids = await collect_visible_document_ids(
                write_client,
                index=index_name,
                query=build_anonymous_filename_query(normalized_filename),
            )
        elif can_delete_own:
            opensearch_client = session_manager.get_user_opensearch_client(user_id, jwt_token)
            document_ids = await collect_visible_document_ids(
                opensearch_client,
                index=index_name,
                query=build_owned_filename_query(normalized_filename, user_id),
            )
        else:
            return (
                {
                    "success": False,
                    "deleted_chunks": 0,
                    "filename": normalized_filename,
                    "message": None,
                    "error": "Access denied: insufficient permissions",
                },
                403,
            )

        if not document_ids:
            if in_closed_library:
                return (
                    {
                        "success": False,
                        "deleted_chunks": 0,
                        "filename": normalized_filename,
                        "message": None,
                        "error": "Access denied: deleting this document needs permission to "
                        "manage the library it is in",
                    },
                    403,
                )
            if can_delete_anonymous:
                return (
                    {
                        "success": False,
                        "deleted_chunks": 0,
                        "filename": normalized_filename,
                        "message": None,
                        "error": "No matching document chunks were deleted. The file may be missing or not deletable in the current user context.",
                    },
                    404,
                )
            opensearch_client = session_manager.get_user_opensearch_client(user_id, jwt_token)
            visible_check = await opensearch_client.search(
                index=index_name,
                body={
                    "query": build_filename_query(normalized_filename),
                    "size": 1,
                    "_source": ["owner"],
                },
            )
            if visible_check.get("hits", {}).get("hits", []):
                return (
                    {
                        "success": False,
                        "deleted_chunks": 0,
                        "filename": normalized_filename,
                        "message": None,
                        "error": "Access denied: only the document owner can delete this file",
                    },
                    403,
                )

            return (
                {
                    "success": False,
                    "deleted_chunks": 0,
                    "filename": normalized_filename,
                    "message": None,
                    "error": "No matching document chunks were deleted. The file may be missing or not deletable in the current user context.",
                },
                404,
            )

        if write_client is None:
            raise RuntimeError("Backend OpenSearch client is unavailable")
        # Asked before the chunks go: afterwards nothing links the filename to its documents.
        original_ids = await document_ids_for_filename(
            write_client, index_name, normalized_filename
        )
        deleted_count = await bulk_delete_document_ids(
            write_client,
            index=index_name,
            document_ids=document_ids,
        )
        logger.info(
            f"Deleted {deleted_count} chunks for filename {normalized_filename}",
            user_id=user_id,
        )

        if deleted_count == 0:
            return (
                {
                    "success": False,
                    "deleted_chunks": 0,
                    "filename": normalized_filename,
                    "message": None,
                    "error": "No matching document chunks were deleted. The file may be missing or not deletable in the current user context.",
                },
                404,
            )

        try:
            await remove_originals_without_chunks(write_client, index_name, original_ids)
        except Exception as cleanup_error:
            logger.warning("Original cleanup failed", error=str(cleanup_error))

        return (
            {
                "success": True,
                "deleted_chunks": deleted_count,
                "filename": normalized_filename,
                "message": f"All documents with filename '{normalized_filename}' deleted successfully",
                "error": None,
            },
            200,
        )
    except Exception as e:
        logger.error(
            "Error deleting documents by filename",
            filename=normalized_filename,
            error=str(e),
        )
        from utils.opensearch_utils import AUTH_ERROR_MESSAGE, is_opensearch_auth_error

        is_auth_error = is_opensearch_auth_error(e)
        status_code = 401 if is_auth_error else 500
        return (
            {
                "success": False,
                # Chunks already confirmed deleted before a partial bulk failure.
                "deleted_chunks": getattr(e, "deleted_count", 0),
                "filename": normalized_filename,
                "message": None,
                "error": (
                    AUTH_ERROR_MESSAGE
                    if is_auth_error
                    else "An internal error has occurred while deleting documents"
                ),
            },
            status_code,
        )


async def _deletable_with_libraries(
    client, index: str, filename: str, user_id: str, *, own: bool, ownerless: bool
) -> tuple[list[str], bool]:
    """Chunk ids the person may delete when library access is managed outside.

    That is what they could delete before, plus everything in the libraries they
    manage, minus what is also in a library they do not manage. The second value
    says whether something was left out for that reason.
    """
    from services.library_access_service import (
        MANAGE,
        collection_ids,
        get_library_access_service,
        libraries_refused,
    )
    from utils.group_acl import COLLECTION_PRINCIPAL_PREFIX
    from utils.opensearch_delete import collect_visible_document_ids

    if client is None:
        raise RuntimeError("Backend OpenSearch client is unavailable")

    def labels(ids) -> dict:
        return {"terms": {"labels": [f"{COLLECTION_PRINCIPAL_PREFIX}{i}" for i in sorted(ids)]}}

    reach: list[dict] = []
    if own:
        reach.append({"term": {"owner": user_id}})
    if ownerless:
        reach.append({"bool": {"must_not": {"exists": {"field": "owner"}}}})
    managed = get_library_access_service().current_grants(user_id).at_least(MANAGE)
    if managed:
        reach.append(labels(managed))
    query: dict = {
        "bool": {
            "filter": [
                {"term": {"filename": filename}},
                {"bool": {"should": reach, "minimum_should_match": 1}},
            ]
        }
    }
    refused = await libraries_refused(
        client, user_id, await collection_ids(client, index, query), MANAGE
    )
    if refused:
        query["bool"]["must_not"] = [labels(refused)]
    ids = await collect_visible_document_ids(client, index=index, query=query)
    return ids, bool(refused)


async def _ensure_index_exists(jwt_token: str = None):
    """Create the OpenSearch index if it doesn't exist yet."""
    from config.settings import clients as app_clients
    from main import init_index

    # Index administration needs more privileges than the per-user client has
    # in SaaS (the end-user JWT can search/write documents but not run admin
    # calls like HEAD /<index> or index creation) — pick the admin-capable
    # client for the run mode.
    opensearch_client = app_clients.create_index_admin_opensearch_client(jwt_token)
    await init_index(opensearch_client)


async def check_filename_exists(
    filename: str,
    session_manager=Depends(get_session_manager),
    user: User = Depends(get_current_user),
):
    """Check if a document with a specific filename already exists"""
    from config.settings import get_index_name

    jwt_token = user.jwt_token

    try:
        opensearch_client = session_manager.get_user_opensearch_client(user.user_id, jwt_token)

        from utils.opensearch_filenames import filename_exists

        logger.debug("Checking filename existence", filename=filename, index_name=get_index_name())
        exists = False

        try:
            exists = await filename_exists(filename, opensearch_client, get_index_name())
        except Exception as search_err:
            if "index_not_found_exception" in str(search_err):
                logger.info("Index does not exist, creating it now before upload")
                await _ensure_index_exists(jwt_token)
                return JSONResponse({"exists": False, "filename": filename}, status_code=200)
            raise

        return JSONResponse({"exists": exists, "filename": filename}, status_code=200)

    except Exception as e:
        logger.error("Error checking filename existence", filename=filename, error=str(e))
        from utils.opensearch_utils import AUTH_ERROR_MESSAGE, is_opensearch_auth_error

        if is_opensearch_auth_error(e):
            return JSONResponse({"error": AUTH_ERROR_MESSAGE}, status_code=401)
        else:
            return JSONResponse({"error": str(e)}, status_code=500)


async def delete_documents_by_filename(
    body: DeleteDocumentBody,
    request: Request,
    session_manager=Depends(get_session_manager),
    rbac=Depends(get_rbac_service),
    user: User = Depends(require_document_delete_permission),
):
    """Delete all documents with a specific filename"""
    can_delete_own = await has_effective_permission(
        request,
        user,
        rbac,
        "knowledge:delete:own",
    )
    can_delete_anonymous = await has_effective_permission(
        request,
        user,
        rbac,
        "knowledge:delete:anonymous",
    )
    payload, status_code = await delete_documents_by_filename_core(
        filename=body.filename,
        session_manager=session_manager,
        user_id=user.user_id,
        jwt_token=user.jwt_token,
        can_delete_own=can_delete_own,
        can_delete_anonymous=can_delete_anonymous,
    )
    return JSONResponse(payload, status_code=status_code)
