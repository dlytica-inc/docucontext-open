"""A file listing carries what its connector recorded about the file.

At ingest a connector stores the file's source id, its source timestamp, its entity tag and
the connector's own ``metadata`` on every chunk (connectors/service.py). The listings dropped
all four, so a client that needs them (who issued a document, its reference, its issue date)
had to search chunks to find out. v1 and v2 listings return them; a file without them, such as
an upload, gets empty values.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from services.file_service import FileService
from services.file_service_v2 import FileServiceV2

FIELDS = ("connector_file_id", "modified_time", "content_etag", "metadata")

SOURCE = {
    "document_id": "d1",
    "filename": "Circular 07 2083-84.pdf",
    "mimetype": "application/pdf",
    "connector_type": "web_documents",
    "source_url": "https://regulator.example/uploads/circular-7.pdf",
    "connector_file_id": "wd1:example:circulars:abc",
    "modified_time": "2026-12-16T00:00:00+00:00",
    "content_etag": "9f2c41aa",
    "metadata": {"doc_type": "circular", "reference": "Circular 7", "issued": "2026-12-16"},
}
UPLOAD = {
    "document_id": "d2",
    "filename": "notes.txt",
    "mimetype": "text/plain",
    "connector_type": "local",
}


def _hit(source):
    return {"file_metadata": {"hits": {"hits": [{"_source": source}]}}, "chunk_count": {"value": 3}}


def _client(result):
    client = MagicMock()
    client.search = AsyncMock(return_value=result)
    sm = MagicMock()
    sm.get_user_opensearch_client.return_value = client
    return sm, client


def _requested(client) -> list[str]:
    """The fields the listing asked OpenSearch for."""
    body = client.search.await_args.kwargs["body"]
    return body["aggs"]["files"]["aggs"]["file_metadata"]["top_hits"]["_source"]


def _by_name(files):
    return {f["filename"]: f for f in files}


@pytest.mark.asyncio
async def test_v1_listing_returns_what_the_connector_recorded():
    sm, client = _client(
        {
            "aggregations": {
                "files": {
                    "buckets": [
                        {"key": SOURCE["filename"], **_hit(SOURCE)},
                        {"key": UPLOAD["filename"], **_hit(UPLOAD)},
                    ]
                }
            }
        }
    )

    files = _by_name((await FileService(sm).list_files(user_id="u"))["files"])

    assert set(FIELDS) <= set(_requested(client))
    synced = files[SOURCE["filename"]]
    assert {k: synced[k] for k in FIELDS} == {k: SOURCE[k] for k in FIELDS}
    upload = files[UPLOAD["filename"]]
    assert {k: upload[k] for k in FIELDS} == {
        "connector_file_id": "",
        "modified_time": "",
        "content_etag": "",
        "metadata": {},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("sort_by", ["filename", "chunk_count"])
async def test_v2_listing_returns_what_the_connector_recorded(sort_by):
    key = {"filename": SOURCE["filename"]} if sort_by == "filename" else f"{SOURCE['filename']}\nd1"
    upload_key = (
        {"filename": UPLOAD["filename"]} if sort_by == "filename" else f"{UPLOAD['filename']}\nd2"
    )
    sm, client = _client(
        {
            "aggregations": {
                "files": {
                    "buckets": [{"key": key, **_hit(SOURCE)}, {"key": upload_key, **_hit(UPLOAD)}]
                }
            }
        }
    )
    svc = FileServiceV2(sm)
    svc._get_file_count = AsyncMock(return_value=(2, False))

    files = _by_name((await svc.list_files(user_id="u", sort_by=sort_by))["files"])

    assert set(FIELDS) <= set(_requested(client))
    synced = files[SOURCE["filename"]]
    assert {k: synced[k] for k in FIELDS} == {k: SOURCE[k] for k in FIELDS}
    assert files[UPLOAD["filename"]]["metadata"] == {}


@pytest.mark.asyncio
async def test_metadata_that_is_not_a_mapping_is_not_passed_on():
    """Older chunks may hold a string or a list there; a client is promised a mapping."""
    odd = {**SOURCE, "metadata": "not a mapping"}
    sm, _ = _client(
        {"aggregations": {"files": {"buckets": [{"key": odd["filename"], **_hit(odd)}]}}}
    )

    files = (await FileService(sm).list_files(user_id="u"))["files"]

    assert files[0]["metadata"] == {}
