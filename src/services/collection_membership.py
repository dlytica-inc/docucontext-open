"""Filter membership ("filters as collections") for ingested documents.

A document joins a saved knowledge filter when its chunks carry the label
``collection:<filter id>`` in the ``labels`` keyword field, and the filter's
``query_data`` holds a matching ``labels`` condition. The existing ``filter_id``
handling on search and chat then scopes results to the filter's members.

Labels are written when an ingest task completes rather than during chunking,
so the Langflow and non-Langflow ingestion paths both get them without flow
edits, and membership is in place before the task reports COMPLETED.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from fastapi.responses import JSONResponse

from models.tasks import TaskStatus
from utils.group_acl import COLLECTION_PRINCIPAL_PREFIX
from utils.logging_config import get_logger

if TYPE_CHECKING:
    from models.tasks import FileTask, UploadTask

logger = get_logger(__name__)

COLLECTION_LABEL_PREFIX = COLLECTION_PRINCIPAL_PREFIX
LABELS_FIELD = "labels"
KNOWLEDGE_FILTERS_INDEX = "knowledge_filters"
FILTER_EDIT_PERMISSION = "kf:edit:own"

_ANONYMOUS_USER_IDS = (None, "", "anonymous")
# Attempts for a write that can lose a race with another writer.
_MAX_WRITE_ATTEMPTS = 3

# Appends each label the chunk does not already carry, to ``labels`` and to
# ``allowed_principals``: there it lets those in who hold it as a principal, which
# is nobody unless a library access service says so. Idempotent, so a retried task
# can run it again safely.
_ADD_LABELS_SCRIPT = """
boolean changed = false;
for (def field : ['labels', 'allowed_principals']) {
    if (ctx._source[field] == null) {
        ctx._source[field] = new ArrayList();
    } else if (!(ctx._source[field] instanceof List)) {
        def existing = ctx._source[field];
        ctx._source[field] = new ArrayList();
        ctx._source[field].add(existing);
    }
    for (def label : params.labels) {
        if (!ctx._source[field].contains(label)) {
            ctx._source[field].add(label);
            changed = true;
        }
    }
}
if (!changed) {
    ctx.op = 'noop';
}
"""


def collection_label(filter_id: str) -> str:
    """The label that marks a chunk as a member of ``filter_id``."""
    return f"{COLLECTION_LABEL_PREFIX}{filter_id}"


def with_own_principal(filter_id: str, principals: Any = None) -> list[str]:
    """A filter's principals: the ones it has, and its own library's but no other's."""
    from utils.group_acl import without_collection_principals

    kept = principals if isinstance(principals, list) else []
    return [*without_collection_principals(kept), collection_label(filter_id)]


def normalize_filter_ids(raw: Iterable[Any] | None) -> list[str]:
    """Drop blanks and duplicates from a ``filter_ids`` form value, keeping order."""
    if not raw or isinstance(raw, str | bytes):
        # A bare string means a direct call that bypassed form parsing.
        raw = [raw] if isinstance(raw, str) else []
    seen: dict[str, None] = {}
    for value in raw:
        if not isinstance(value, str):
            continue
        value = value.strip()
        if value:
            seen.setdefault(value, None)
    return list(seen)


async def validate_ingest_filter_ids(
    filter_ids: list[str],
    *,
    request,
    user,
    rbac,
    knowledge_filter_service,
) -> JSONResponse | None:
    """Reject the ingest request if any filter is unknown or not editable.

    The rules match ``PUT /knowledge-filter/{id}``: the caller must be able to
    see the filter (the DLS-scoped lookup finds it) and hold ``kf:edit:own``.
    Returns an error response, or None when every filter is acceptable.
    """
    if not filter_ids:
        return None

    from auth.permission_dependencies import has_effective_permission
    from services.library_access_service import (
        CONTRIBUTE,
        is_collection,
        is_library_access_managed,
        may,
        name_is_taken,
    )

    if not await has_effective_permission(request, user, rbac, FILTER_EDIT_PERMISSION):
        return JSONResponse(
            {
                "error": "Insufficient permissions to add documents to a knowledge filter",
                "required_permission": FILTER_EDIT_PERMISSION,
            },
            status_code=403,
        )

    for filter_id in filter_ids:
        result = await knowledge_filter_service.get_knowledge_filter(
            filter_id, user_id=user.user_id, jwt_token=user.jwt_token
        )
        if not result.get("success"):
            return JSONResponse(
                {"error": f"Knowledge filter {filter_id} not found", "filter_id": filter_id},
                status_code=404,
            )
        filter_doc = result.get("filter") or {}
        if is_library_access_managed():
            if not may(user.user_id, filter_id, filter_doc, CONTRIBUTE):
                return JSONResponse(
                    {
                        "error": "You can open this library but not add documents to it",
                        "filter_id": filter_id,
                    },
                    status_code=403,
                )
            # Its first document makes this filter a library.
            if not is_collection(filter_id, filter_doc) and await name_is_taken(
                _admin_client(), filter_doc.get("name") or "", filter_id
            ):
                return JSONResponse(
                    {"error": "Another library has this name", "filter_id": filter_id},
                    status_code=409,
                )
        scoped_by = filter_scope(filter_doc)
        if scoped_by:
            return JSONResponse(
                {
                    "error": (
                        f"Knowledge filter {filter_id} is also scoped by "
                        f"{', '.join(scoped_by)}. Documents can only be added to a "
                        "filter that has no other conditions."
                    ),
                    "filter_id": filter_id,
                    "scoped_by": scoped_by,
                },
                status_code=400,
            )
    return None


def _admin_client() -> Any:
    from config.settings import clients

    if clients.opensearch is None:
        raise RuntimeError("Backend OpenSearch client is unavailable")
    return clients.opensearch


def filter_scope(filter_doc: dict) -> list[str]:
    """The conditions, other than membership, that narrow what a filter matches.

    Search requires a document to match every condition, so a member must also
    fall inside this scope to be returned. Ingest rejects filters that have one
    rather than adding members the filter would not return.
    """
    from api.v1._filter_resolution import _strip_wildcards

    filters = _query_data(filter_doc).get("filters")
    concrete = _strip_wildcards(filters if isinstance(filters, dict) else None)
    return sorted(key for key in concrete if key != LABELS_FIELD)


def build_own_document_chunks_query(
    document_id: str, user_id: str | None, shared: bool = False
) -> dict:
    """Chunks of ``document_id`` that belong to ``user_id``.

    For the anonymous (no-auth) user, chunks indexed without an owner count as
    theirs too. So they do for a file the caller synced as ``shared``: those
    chunks have no owner, and only someone allowed to share gets that far.

    ``document_id`` may be the id a connector gave the file: those chunks hold a
    hash in ``document_id`` and the connector's id in ``connector_file_id``.
    """
    owner_clause = _owner_clause(user_id, shared)
    return {
        "bool": {
            "filter": [
                {
                    "bool": {
                        "should": [
                            {"term": {"document_id": document_id}},
                            {"term": {"connector_file_id": document_id}},
                            # Indexes made before the explicit mapping.
                            {"term": {"connector_file_id.keyword": document_id}},
                        ],
                        "minimum_should_match": 1,
                    }
                },
                owner_clause,
            ]
        }
    }


def _owner_clause(user_id: str | None, shared: bool) -> dict:
    from utils.opensearch_queries import build_owner_or_shared_filter

    if user_id in _ANONYMOUS_USER_IDS:
        return build_owner_or_shared_filter("anonymous")
    if shared and user_id:
        return build_owner_or_shared_filter(user_id)
    return {"term": {"owner": user_id}}


def _own_filename_query(filename: str, user_id: str | None, shared: bool = False) -> dict:
    """Chunks indexed under ``filename`` (or one of its aliases) owned by ``user_id``."""
    from utils.file_utils import get_filename_aliases

    owner_clause = _owner_clause(user_id, shared)
    names = get_filename_aliases(filename) or [filename]
    return {"bool": {"filter": [{"terms": {"filename": names}}, owner_clause]}}


async def carry_over_memberships(
    file_task: FileTask,
    filename: str,
    user_id: str | None,
    *,
    includes_ownerless: bool = False,
) -> None:
    """Before a replace deletes a file's chunks, keep the filters they belonged to.

    The new chunks are labeled when the task completes, from
    ``file_task.filter_ids``, so the old memberships are merged in there.

    With a library access service, replacing changes what is in those libraries:
    raises LibraryAccessDenied when the person can no longer add to one of them.
    ``includes_ownerless`` says that the replace will delete ownerless chunks too.
    """
    from config.settings import clients, get_index_name
    from services.library_access_service import (
        CONTRIBUTE,
        LibraryAccessDenied,
        is_library_access_managed,
        libraries_refused,
    )

    managed = is_library_access_managed()
    if clients.opensearch is None:
        return
    try:
        response = await clients.opensearch.search(
            index=get_index_name(),
            body={
                "size": 0,
                "query": _own_filename_query(
                    filename, user_id, file_task.shared or (managed and includes_ownerless)
                ),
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
    except Exception as e:
        logger.warning(
            "Could not read filter memberships before replacing a document",
            filename=filename,
            error=str(e),
        )
        if managed:
            raise
        # The processor overwrites file_task.result when the file finishes, so
        # the warning is added at completion, in apply_collection_labels.
        file_task.collection_carry_over_failed = True
        return
    if not isinstance(response, dict):
        return
    buckets = (response.get("aggregations") or {}).get("labels", {}).get("buckets", [])
    previous = [
        key[len(COLLECTION_LABEL_PREFIX) :]
        for key in (bucket.get("key") for bucket in buckets)
        if isinstance(key, str) and key.startswith(COLLECTION_LABEL_PREFIX)
    ]
    if managed and await libraries_refused(
        clients.opensearch, user_id, previous, CONTRIBUTE, file_task.contributable_filter_ids
    ):
        raise LibraryAccessDenied(
            f"'{filename}' is in a library you cannot add to, so it was not replaced"
        )
    if previous:
        file_task.filter_ids = tuple(dict.fromkeys([*file_task.filter_ids, *previous]))


async def _find_own_document_id(
    os_client, index_name: str, filename: str, user_id: str | None, shared: bool = False
) -> str | None:
    response = await os_client.search(
        index=index_name,
        body={
            "size": 1,
            "_source": ["document_id"],
            "query": _own_filename_query(filename, user_id, shared),
        },
    )
    hits = ((response or {}).get("hits") or {}).get("hits") or []
    return (hits[0].get("_source") or {}).get("document_id") if hits else None


def _wants_membership(file_task: FileTask) -> bool:
    return bool(file_task.filter_ids) and not file_task.collection_labels_applied


def _labelable(file_task: FileTask) -> bool:
    if not _wants_membership(file_task) or not file_task.document_id:
        return False
    # SKIPPED with a document_id means identical content is already indexed:
    # it still belongs in the requested filters.
    return file_task.status in (TaskStatus.COMPLETED, TaskStatus.SKIPPED)


def _skipped_by_filename(file_task: FileTask) -> bool:
    """A filename duplicate: skipped before its document_id was known."""
    return (
        _wants_membership(file_task)
        and file_task.status == TaskStatus.SKIPPED
        and not file_task.document_id
    )


def _warn(file_task: FileTask) -> None:
    result = file_task.result if isinstance(file_task.result, dict) else {}
    result["collection_warning"] = "The document could not be added to its filters."
    file_task.result = result


def _is_version_conflict(error: Exception) -> bool:
    return getattr(error, "status_code", None) == 409 or "ConflictError" in type(error).__name__


async def _get_filter_hit(os_client, filter_id: str) -> dict | None:
    """The raw ``get`` response for a filter (with seq_no), or None if it's gone."""
    try:
        result = await os_client.get(index=KNOWLEDGE_FILTERS_INDEX, id=filter_id)
    except Exception as e:
        if "not_found" in str(e) or "NotFoundError" in type(e).__name__:
            return None
        raise
    if not result.get("found"):
        return None
    return result


async def _load_filter(os_client, filter_id: str) -> dict | None:
    hit = await _get_filter_hit(os_client, filter_id)
    if hit is None:
        return None
    return hit.get("_source") or {}


def _query_data(filter_doc: dict) -> dict:
    raw = filter_doc.get("query_data") or "{}"
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _with_collection_condition(query_data: dict, label: str) -> dict | None:
    """``query_data`` with ``label`` in its ``labels`` condition, or None if present.

    A ``"*"`` entry is dropped: a dimension holding the wildcard is treated as
    unscoped, which would stop the filter restricting to its members. Other
    concrete labels are kept.
    """
    filters = query_data.get("filters")
    if not isinstance(filters, dict):
        filters = {}
    labels = filters.get(LABELS_FIELD)
    if not isinstance(labels, list):
        labels = []
    if label in labels and "*" not in labels:
        return None
    concrete = [value for value in labels if value != "*" and value != label]
    return {**query_data, "filters": {**filters, LABELS_FIELD: [*concrete, label]}}


_access_fields_checked = False


async def ensure_access_fields(client: Any, index: str) -> None:
    """Map ``allowed_principals`` as a keyword before the first library principal is
    written: an index from an older release would guess text, which never matches."""
    from utils.opensearch_init import _ensure_keyword_mappings

    for name in (index, KNOWLEDGE_FILTERS_INDEX):
        await _ensure_keyword_mappings(client, name, ["allowed_principals"])


async def ensure_access_fields_once(client: Any) -> None:
    global _access_fields_checked
    if _access_fields_checked:
        return
    from config.settings import get_index_name

    await ensure_access_fields(client, get_index_name())
    _access_fields_checked = True


async def _ensure_filter_condition(os_client, filter_id: str) -> bool:
    """Add ``labels: [collection:<id>]`` to the filter if it isn't there yet, and
    the same label to the principals that may see it. Returns whether it changed.

    Reads the current filter and writes back with its sequence number, so an
    edit made since the read is never overwritten: on a conflict it reloads
    and merges again.
    """
    label = collection_label(filter_id)
    for attempt in range(1, _MAX_WRITE_ATTEMPTS + 1):
        hit = await _get_filter_hit(os_client, filter_id)
        if hit is None:
            logger.warning(
                "Knowledge filter no longer exists; skipping collection condition",
                filter_id=filter_id,
            )
            return False
        source = hit.get("_source") or {}
        changes: dict[str, Any] = {}
        updated = _with_collection_condition(_query_data(source), label)
        if updated is not None:
            changes["query_data"] = json.dumps(updated)
            changes["updated_at"] = datetime.now(UTC).isoformat()
        principals = with_own_principal(filter_id, source.get("allowed_principals"))
        if principals != source.get("allowed_principals"):
            changes["allowed_principals"] = principals
        if not changes:
            return False
        try:
            await os_client.update(
                index=KNOWLEDGE_FILTERS_INDEX,
                id=filter_id,
                body={"doc": changes},
                if_seq_no=hit.get("_seq_no"),
                if_primary_term=hit.get("_primary_term"),
                refresh="wait_for",
            )
        except Exception as e:
            if _is_version_conflict(e) and attempt < _MAX_WRITE_ATTEMPTS:
                continue
            raise
        logger.info("Added collection condition to knowledge filter", filter_id=filter_id)
        return True
    return False


async def _label_document_chunks(
    os_client,
    index_name: str,
    document_id: str,
    user_id: str | None,
    labels: list[str],
    shared: bool = False,
) -> None:
    """Add ``labels`` to the caller's chunks of a document, retrying conflicts.

    ``conflicts="proceed"`` lets OpenSearch finish the pass when a chunk changes
    under it, but those chunks are left unlabeled; the script is idempotent, so
    rerunning it picks them up. Raises if any chunk is still unlabeled after the
    last attempt.
    """
    for attempt in range(1, _MAX_WRITE_ATTEMPTS + 1):
        response = await os_client.update_by_query(
            index=index_name,
            body={
                "query": build_own_document_chunks_query(document_id, user_id, shared),
                "script": {
                    "lang": "painless",
                    "source": _ADD_LABELS_SCRIPT,
                    "params": {"labels": labels},
                },
            },
            refresh=True,
            conflicts="proceed",
        )
        response = response if isinstance(response, dict) else {}
        failures = response.get("failures") or []
        conflicts = response.get("version_conflicts") or 0
        if failures:
            raise RuntimeError(f"update_by_query reported {len(failures)} failure(s)")
        if not response.get("total"):
            # The content is indexed, but not as the caller's own document
            # (another user's, shared, or sample data), so nothing joined.
            raise RuntimeError("No chunks of the document are owned by the caller")
        if not conflicts:
            return
        logger.debug(
            "Collection label write hit version conflicts; retrying",
            document_id=document_id,
            version_conflicts=conflicts,
            attempt=attempt,
        )
    raise RuntimeError(
        f"{conflicts} chunk(s) still conflicted after {_MAX_WRITE_ATTEMPTS} attempts"
    )


async def apply_collection_labels(upload_task: UploadTask, user_id: str | None) -> None:
    """Stamp filter membership on every successfully ingested file in the task.

    Runs after the index refresh and before the task is marked COMPLETED, so a
    caller polling for COMPLETED sees membership already in place. Uses the
    admin client: the caller's JWT may have expired by the time a long task
    finishes, and access was checked when the request came in.

    A file skipped as a filename duplicate joins through the caller's existing
    document with that name. A filter deleted since the request was accepted is
    skipped with a warning logged.

    Anything else that keeps a file out of its filters is logged and recorded
    as ``collection_warning`` on the file's result: no document of the caller's
    to label, a filter that could not be loaded, a failed label write
    (including chunks still conflicted after retries), or a failed condition
    write. The file stays COMPLETED (or SKIPPED), because its chunks were
    indexed, and is not marked labeled. Nothing retries it automatically: only
    a later finalizer of the same task (files appended with
    ``existing_task_id``) runs this again, and a success there clears the
    warning. Every write is idempotent, so running again is safe.
    """
    for file_task in upload_task.file_tasks.values():
        if file_task.collection_carry_over_failed:
            _warn(file_task)

    candidates = [
        ft for ft in upload_task.file_tasks.values() if _labelable(ft) or _skipped_by_filename(ft)
    ]
    if not candidates:
        return

    from config.settings import clients, get_index_name

    os_client = clients.opensearch
    if os_client is None:
        logger.error("Cannot apply collection labels: OpenSearch client unavailable")
        return
    index_name = get_index_name()

    pending: list[FileTask] = []
    for file_task in candidates:
        if file_task.document_id:
            pending.append(file_task)
            continue
        try:
            document_id = await _find_own_document_id(
                os_client, index_name, file_task.filename or "", user_id, file_task.shared
            )
        except Exception as e:
            logger.error(
                "Failed to look up the document a duplicate file was skipped for",
                task_id=upload_task.task_id,
                filename=file_task.filename,
                error=str(e),
            )
            document_id = None
        if document_id:
            file_task.document_id = document_id
            pending.append(file_task)
        else:
            _warn(file_task)
    if not pending:
        return

    filter_docs: dict[str, dict | None] = {}
    unavailable: set[str] = set()
    for filter_id in {fid for ft in pending for fid in ft.filter_ids}:
        try:
            filter_docs[filter_id] = await _load_filter(os_client, filter_id)
        except Exception as e:
            # Not the same as deleted: the file keeps a warning instead of
            # being marked applied.
            logger.error(
                "Failed to load knowledge filter for collection labels",
                filter_id=filter_id,
                error=str(e),
            )
            filter_docs[filter_id] = None
            unavailable.add(filter_id)
            continue
        if filter_docs[filter_id] is None:
            logger.warning(
                "Knowledge filter no longer exists; skipping collection label",
                filter_id=filter_id,
                task_id=upload_task.task_id,
            )

    await ensure_access_fields_once(os_client)

    # Files whose chunks were labeled, with the live filters they belong to. A
    # file is marked applied only once each of those filters has its condition.
    labeled_files: list[tuple[FileTask, list[str]]] = []
    labeled_filters: set[str] = set()
    for file_task in pending:
        live_ids = [fid for fid in file_task.filter_ids if filter_docs.get(fid) is not None]
        if not live_ids:
            if unavailable.intersection(file_task.filter_ids):
                _warn(file_task)
            else:
                file_task.collection_labels_applied = True
            continue
        labels = [collection_label(fid) for fid in live_ids]
        try:
            await _label_document_chunks(
                os_client, index_name, file_task.document_id, user_id, labels, file_task.shared
            )
        except Exception as e:
            logger.error(
                "Failed to apply collection labels",
                task_id=upload_task.task_id,
                document_id=file_task.document_id,
                filter_ids=live_ids,
                error=str(e),
            )
            _warn(file_task)
            continue
        labeled_files.append((file_task, live_ids))
        labeled_filters.update(live_ids)

    failed_conditions: set[str] = set()
    for filter_id in labeled_filters:
        try:
            await _ensure_filter_condition(os_client, filter_id)
        except Exception as e:
            failed_conditions.add(filter_id)
            logger.error(
                "Failed to add collection condition to knowledge filter",
                filter_id=filter_id,
                error=str(e),
            )

    for file_task, live_ids in labeled_files:
        if failed_conditions.intersection(live_ids) or unavailable.intersection(
            file_task.filter_ids
        ):
            _warn(file_task)
            continue
        file_task.collection_labels_applied = True
        if isinstance(file_task.result, dict):
            file_task.result.pop("collection_warning", None)

    if labeled_filters:
        try:
            from services.search_cache import invalidate_corpus_caches

            invalidate_corpus_caches()
        except Exception:
            pass
        from services.library_access_service import libraries_changed

        libraries_changed()
