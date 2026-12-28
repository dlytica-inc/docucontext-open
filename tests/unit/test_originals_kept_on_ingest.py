"""With object storage configured, the file that is ingested is kept there.

It is written once Docling has accepted the file and before the ingestion flow
runs, under the same document id the chunks get: a passage then always has its
original, and a file that cannot be kept is not indexed without one.
"""

import io
from unittest.mock import AsyncMock

import pytest

from services.langflow_file_service import LangflowFileService
from utils.hash_utils import hash_id


class RecordingStore:
    def __init__(self, events, fail=False):
        self.events = events
        self.fail = fail
        self.saved = {}

    async def put(self, document_id, content, *, filename, mimetype, source_url=None):
        if self.fail:
            raise RuntimeError("bucket refused the write")
        self.events.append("stored")
        self.saved[document_id] = (content, filename, mimetype, source_url)
        return f"s3://b/{document_id}/original"


def _service(store, events, docling_error=None):
    docling = AsyncMock()
    if docling_error:
        docling.upload_to_docling_direct_async.side_effect = docling_error
    else:
        docling.upload_to_docling_direct_async.return_value = "task-1"
    service = LangflowFileService(docling_service=docling, original_store=store)

    async def run(**_):
        events.append("ingested")
        return {"status": "ok"}

    service.run_ingestion_flow = AsyncMock(side_effect=run)
    return service


@pytest.mark.asyncio
async def test_an_upload_is_kept_under_its_content_hash_before_it_is_indexed():
    events = []
    store = RecordingStore(events)
    content = b"%PDF-1.7 the file"

    await _service(store, events).upload_and_ingest_file(
        file_tuple=("upload_1234.pdf", content, "application/pdf"),
        original_filename="Circular 07.pdf",
        owner="u1",
    )

    assert events == ["stored", "ingested"]
    document_id = hash_id(io.BytesIO(content))
    assert store.saved[document_id] == (content, "Circular 07.pdf", "application/pdf", None)


@pytest.mark.asyncio
async def test_a_connector_file_is_kept_under_the_id_its_chunks_carry():
    events = []
    store = RecordingStore(events)

    await _service(store, events).upload_and_ingest_file(
        file_tuple=("a.md", b"# text", "text/markdown"),
        document_id="nrb::/bfr/a/",
        connector_file_id="nrb::/bfr/a/",
        source_url="https://www.nrb.org.np/a.pdf",
    )

    document_id = hash_id(io.BytesIO(b"nrb::/bfr/a/"))
    assert store.saved[document_id] == (
        b"# text",
        "a.md",
        "text/markdown",
        "https://www.nrb.org.np/a.pdf",
    )


@pytest.mark.asyncio
async def test_a_file_that_cannot_be_kept_is_not_indexed():
    events = []
    service = _service(RecordingStore(events, fail=True), events)

    with pytest.raises(RuntimeError, match="original"):
        await service.upload_and_ingest_file(file_tuple=("a.pdf", b"x", "application/pdf"))

    service.run_ingestion_flow.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_file_docling_refuses_is_not_kept():
    events = []
    store = RecordingStore(events)
    service = _service(store, events, docling_error=ValueError("unsupported"))

    with pytest.raises(Exception, match="unsupported"):
        await service.upload_and_ingest_file(file_tuple=("a.pdf", b"x", "application/pdf"))

    assert store.saved == {}


@pytest.mark.asyncio
async def test_without_a_store_ingestion_is_unchanged(monkeypatch):
    monkeypatch.setattr("services.original_store._store", None)
    events = []
    service = _service(None, events)

    result = await service.upload_and_ingest_file(file_tuple=("a.pdf", b"x", "application/pdf"))

    assert result["status"] == "success"
    assert events == ["ingested"]
