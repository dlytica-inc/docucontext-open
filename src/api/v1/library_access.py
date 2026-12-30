"""
Public API v1: prepare existing libraries for a library access service.

POST /v1/library-access/backfill   administrators only
"""

from fastapi import Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config.settings import clients, get_index_name
from dependencies import require_api_key_permission
from services.library_access_backfill import run_library_access_backfill
from services.rbac_service import is_rbac_enforced
from session_manager import User
from utils.logging_config import get_logger

logger = get_logger(__name__)


class LibraryAccessBackfillBody(BaseModel):
    dry_run: bool = True
    # Name or id of one library; all of them when left out.
    library: str | None = None
    # Owner for the documents of `library` that have none.
    assign_owner: str | None = None


async def backfill_endpoint(
    body: LibraryAccessBackfillBody,
    user: User = Depends(require_api_key_permission("config:write")),
):
    """Let the library access service open existing libraries. Counts only, by default."""
    if body.assign_owner is not None and not is_rbac_enforced():
        # Without RBAC every signed-in user passes the permission check above.
        return JSONResponse(
            {"error": "Giving documents an owner needs OPENRAG_RBAC_ENFORCE=true"}, status_code=403
        )
    if clients.opensearch is None:
        return JSONResponse({"error": "The search backend is unavailable"}, status_code=503)
    try:
        result = await run_library_access_backfill(
            clients.opensearch,
            get_index_name(),
            dry_run=body.dry_run,
            library=body.library,
            assign_owner=body.assign_owner,
        )
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        logger.error("Library access backfill failed", error=str(e))
        return JSONResponse(
            {"error": "The backfill stopped before it was done; it is safe to run again"},
            status_code=500,
        )
    return JSONResponse(result)
