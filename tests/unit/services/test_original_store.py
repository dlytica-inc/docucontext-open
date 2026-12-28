"""Originals are kept in S3-compatible object storage, one object per document.

The store is off unless a bucket is configured, so an install without object
storage behaves as before.
"""

import io

import pytest
from botocore.exceptions import ClientError

from services.original_store import OriginalStore, StoredOriginal


class FakeS3:
    """The three S3 calls the store makes, over a dict."""

    def __init__(self):
        self.objects: dict[tuple[str, str], dict] = {}
        self.puts = 0
        self.fail_put = False

    def put_object(self, *, Bucket, Key, Body, ContentType, Metadata):
        if self.fail_put:
            raise ClientError({"Error": {"Code": "AccessDenied"}}, "PutObject")
        self.puts += 1
        self.objects[(Bucket, Key)] = {
            "Body": bytes(Body),
            "ContentType": ContentType,
            "Metadata": dict(Metadata),
        }
        return {}

    def _find(self, Bucket, Key, op):
        try:
            return self.objects[(Bucket, Key)]
        except KeyError:
            code = "404" if op == "HeadObject" else "NoSuchKey"
            raise ClientError({"Error": {"Code": code}}, op) from None

    def head_object(self, *, Bucket, Key):
        found = self._find(Bucket, Key, "HeadObject")
        return {"ContentLength": len(found["Body"]), "Metadata": found["Metadata"]}

    def get_object(self, *, Bucket, Key):
        found = self._find(Bucket, Key, "GetObject")
        return {
            "Body": io.BytesIO(found["Body"]),
            "ContentType": found["ContentType"],
            "Metadata": found["Metadata"],
        }


@pytest.fixture
def s3():
    return FakeS3()


@pytest.fixture
def store(s3):
    return OriginalStore(client=s3, bucket="sc-test", prefix="docucontext/acme/originals")


def test_off_without_a_bucket():
    assert OriginalStore.from_env({}) is None
    assert OriginalStore.from_env({"OPENRAG_ORIGINALS_S3_ENDPOINT": "https://s3.example"}) is None


def test_from_env_reads_bucket_prefix_and_endpoint():
    made = {}

    def factory(**kwargs):
        made.update(kwargs)
        return FakeS3()

    store = OriginalStore.from_env(
        {
            "OPENRAG_ORIGINALS_S3_BUCKET": "sc-test",
            "OPENRAG_ORIGINALS_S3_PREFIX": "/docucontext/acme/originals/",
            "OPENRAG_ORIGINALS_S3_ENDPOINT": "https://s3.example",
            "OPENRAG_ORIGINALS_S3_REGION": "eu-west-par",
            "OPENRAG_ORIGINALS_S3_ACCESS_KEY_ID": "id",
            "OPENRAG_ORIGINALS_S3_SECRET_ACCESS_KEY": "secret",
        },
        client_factory=factory,
    )
    assert store.bucket == "sc-test"
    assert store.key_for("abc") == "docucontext/acme/originals/abc/original"
    assert made["endpoint_url"] == "https://s3.example"
    assert made["region_name"] == "eu-west-par"
    assert made["aws_access_key_id"] == "id"
    assert made["aws_secret_access_key"] == "secret"


def test_default_prefix():
    store = OriginalStore.from_env(
        {"OPENRAG_ORIGINALS_S3_BUCKET": "b"}, client_factory=lambda **_: FakeS3()
    )
    assert store.key_for("abc") == "docucontext/originals/abc/original"


@pytest.mark.parametrize("bad", ["", "a/b", "..", "a b", "x" * 200, "naïve"])
def test_an_id_that_is_not_a_plain_token_is_refused(store, bad):
    with pytest.raises(ValueError):
        store.key_for(bad)


@pytest.mark.asyncio
async def test_put_then_get_returns_the_same_file(store, s3):
    name = "NRB CEO’s Remuneration दिशानिर्देश 2068.pdf"
    uri = await store.put(
        "8Nxum_zUkSVomAAVle97VdjO",
        b"%PDF-1.7 bytes",
        filename=name,
        mimetype="application/pdf",
        source_url="https://www.nrb.org.np/a.pdf",
    )
    assert uri == "s3://sc-test/docucontext/acme/originals/8Nxum_zUkSVomAAVle97VdjO/original"
    stored = s3.objects[("sc-test", "docucontext/acme/originals/8Nxum_zUkSVomAAVle97VdjO/original")]
    # S3 user metadata travels in HTTP headers: ASCII only.
    assert all(value.isascii() for value in stored["Metadata"].values())

    got = await store.get("8Nxum_zUkSVomAAVle97VdjO")
    assert isinstance(got, StoredOriginal)
    assert got.content == b"%PDF-1.7 bytes"
    assert got.filename == name
    assert got.mimetype == "application/pdf"
    assert got.source_url == "https://www.nrb.org.np/a.pdf"


@pytest.mark.asyncio
async def test_text_content_is_stored_as_utf8(store):
    await store.put("doc1", "नेपाल", filename="a.md", mimetype="text/markdown")
    assert (await store.get("doc1")).content == "नेपाल".encode()


@pytest.mark.asyncio
async def test_get_of_a_document_never_stored_is_none(store):
    assert await store.get("missing") is None
    assert await store.exists("missing") is False


@pytest.mark.asyncio
async def test_ensure_writes_once(store, s3):
    assert await store.ensure("doc1", b"a", filename="a.txt", mimetype="text/plain") is True
    assert await store.ensure("doc1", b"a", filename="a.txt", mimetype="text/plain") is False
    assert s3.puts == 1


@pytest.mark.asyncio
async def test_a_refused_write_is_an_error(store, s3):
    s3.fail_put = True
    with pytest.raises(ClientError):
        await store.put("doc1", b"a", filename="a.txt", mimetype="text/plain")


@pytest.mark.asyncio
async def test_an_error_other_than_missing_is_not_read_as_missing(store, s3):
    def denied(**_):
        raise ClientError({"Error": {"Code": "AccessDenied"}}, "HeadObject")

    s3.head_object = denied
    with pytest.raises(ClientError):
        await store.exists("doc1")
