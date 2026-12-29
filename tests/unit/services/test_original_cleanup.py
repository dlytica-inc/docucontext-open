"""An original goes when the last passage of its document goes.

The same document id can sit under more than one owner, so the object is kept
until no chunk carries the id. Cleaning up never fails a delete: a store or
search error leaves the object where it is.
"""

import pytest
from botocore.exceptions import ClientError

from services.original_cleanup import document_ids_for_filename, remove_originals_without_chunks
from services.original_store import OriginalStore


class Index:
    """Chunks as (document_id, filename) pairs, queried the two ways the cleanup does."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.fail = False

    async def search(self, *, index, body, **_):
        if self.fail:
            raise RuntimeError("search is down")
        term = body["query"]["term"]
        if "filename" in term:
            ids = sorted({d for d, f in self.chunks if f == term["filename"]})
            return {"aggregations": {"ids": {"buckets": [{"key": i} for i in ids]}}}
        hits = [{"_id": "c"} for d, _ in self.chunks if d == term["document_id"]]
        return {"hits": {"hits": hits[:1]}}


class Store:
    def __init__(self, held, fail=False):
        self.held = set(held)
        self.fail = fail

    async def delete(self, document_id):
        if self.fail:
            raise RuntimeError("bucket refused")
        self.held.discard(document_id)


class S3:
    def __init__(self):
        self.deleted = []

    def delete_object(self, *, Bucket, Key):
        self.deleted.append((Bucket, Key))
        return {}


@pytest.mark.asyncio
async def test_the_store_deletes_one_object():
    s3 = S3()
    await OriginalStore(client=s3, bucket="b", prefix="p").delete("doc1")
    assert s3.deleted == [("b", "p/doc1/original")]


@pytest.mark.asyncio
async def test_the_store_refuses_an_id_that_could_name_another_object():
    with pytest.raises(ValueError):
        await OriginalStore(client=S3(), bucket="b", prefix="p").delete("../x")


@pytest.mark.asyncio
async def test_ids_under_a_filename():
    index = Index([("d1", "a.pdf"), ("d1", "a.pdf"), ("d2", "a.pdf"), ("d3", "b.pdf")])
    assert await document_ids_for_filename(index, "documents", "a.pdf") == ["d1", "d2"]


@pytest.mark.asyncio
async def test_ids_under_a_filename_when_the_search_fails_is_empty():
    index = Index([("d1", "a.pdf")])
    index.fail = True
    assert await document_ids_for_filename(index, "documents", "a.pdf") == []


@pytest.mark.asyncio
async def test_only_documents_with_no_chunk_left_lose_their_original():
    index = Index([("shared", "a.pdf")])  # someone else's copy of the same file is still indexed
    store = Store({"gone", "shared", "other"})

    removed = await remove_originals_without_chunks(index, "documents", ["gone", "shared"], store)

    assert removed == 1
    assert store.held == {"shared", "other"}


@pytest.mark.asyncio
async def test_without_object_storage_nothing_happens():
    assert await remove_originals_without_chunks(Index([]), "documents", ["gone"], None) == 0


@pytest.mark.asyncio
async def test_a_store_error_is_swallowed():
    store = Store({"gone"}, fail=True)
    assert await remove_originals_without_chunks(Index([]), "documents", ["gone"], store) == 0
    assert store.held == {"gone"}


@pytest.mark.asyncio
async def test_when_the_index_cannot_be_asked_the_original_stays():
    index = Index([])
    index.fail = True
    store = Store({"gone"})
    assert await remove_originals_without_chunks(index, "documents", ["gone"], store) == 0
    assert store.held == {"gone"}


@pytest.mark.asyncio
async def test_missing_object_error_from_s3_is_not_an_error():
    class Gone(S3):
        def delete_object(self, **_):
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "DeleteObject")

    await OriginalStore(client=Gone(), bucket="b", prefix="p").delete("doc1")


class Listing:
    """A store that can list what it holds, with each object's age in seconds."""

    def __init__(self, ages):
        self.ages = dict(ages)

    async def stored_documents(self):
        return dict(self.ages)

    async def delete(self, document_id):
        del self.ages[document_id]


@pytest.mark.asyncio
async def test_a_sweep_removes_old_originals_that_no_document_has():
    from services.original_cleanup import sweep_orphaned_originals

    index = Index([("kept", "a.pdf")])
    store = Listing({"kept": 9000, "orphan": 9000, "just-written": 30})

    removed = await sweep_orphaned_originals(index, "documents", store, older_than_seconds=3600)

    # An original is written before its chunks: a young object may simply not be indexed yet.
    assert removed == ["orphan"]
    assert set(store.ages) == {"kept", "just-written"}


@pytest.mark.asyncio
async def test_a_dry_sweep_only_reports():
    from services.original_cleanup import sweep_orphaned_originals

    store = Listing({"orphan": 9000})
    removed = await sweep_orphaned_originals(Index([]), "documents", store, dry_run=True)
    assert removed == ["orphan"] and set(store.ages) == {"orphan"}


@pytest.mark.asyncio
async def test_stored_documents_lists_ids_and_ages():
    import datetime as dt

    class Pages:
        def paginate(self, *, Bucket, Prefix):
            assert (Bucket, Prefix) == ("b", "p/")
            now = dt.datetime.now(dt.UTC)
            yield {
                "Contents": [
                    {"Key": "p/doc1/original", "LastModified": now - dt.timedelta(seconds=100)},
                    {"Key": "p/stray.txt", "LastModified": now},
                ]
            }

    class Client:
        def get_paginator(self, name):
            assert name == "list_objects_v2"
            return Pages()

    ages = await OriginalStore(client=Client(), bucket="b", prefix="p").stored_documents()
    assert list(ages) == ["doc1"] and 99 <= ages["doc1"] <= 110
