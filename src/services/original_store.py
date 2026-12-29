"""Keep each ingested document's original file in S3-compatible object storage.

OpenSearch holds a document's text and vectors; the file itself is otherwise
gone once it is ingested. With a bucket configured, the file that was ingested
is written to::

    s3://<bucket>/<prefix>/<document_id>/original

``document_id`` is the id the chunks carry, so the object is found from any
passage without a lookup table. The filename, the address the file came from
and its type travel as object metadata.

The store is off unless ``OPENRAG_ORIGINALS_S3_BUCKET`` is set.

Environment:
    OPENRAG_ORIGINALS_S3_BUCKET             bucket name (required to turn the store on)
    OPENRAG_ORIGINALS_S3_PREFIX             key prefix, default ``docucontext/originals``
    OPENRAG_ORIGINALS_S3_ENDPOINT           endpoint URL of an S3-compatible service
    OPENRAG_ORIGINALS_S3_REGION             region name
    OPENRAG_ORIGINALS_S3_ACCESS_KEY_ID      credentials; without them boto3's own
    OPENRAG_ORIGINALS_S3_SECRET_ACCESS_KEY  chain applies
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, unquote

from utils.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_PREFIX = "docucontext/originals"
OBJECT_NAME = "original"

# A document id is a content or id hash (URL-safe base64) or a UUID. Anything
# else would let a caller choose the object key.
_DOCUMENT_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_MISSING_CODES = frozenset({"404", "NoSuchKey", "NotFound"})


@dataclass(frozen=True)
class StoredOriginal:
    content: bytes
    filename: str
    mimetype: str
    source_url: str = ""


def _is_missing(error: Exception) -> bool:
    response = getattr(error, "response", None) or {}
    return str((response.get("Error") or {}).get("Code")) in _MISSING_CODES


def _boto3_client(**kwargs: Any):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 3, "mode": "standard"},
            connect_timeout=10,
            read_timeout=60,
        ),
        **kwargs,
    )


class OriginalStore:
    """Read and write originals. Calls block in boto3, so they run in a thread."""

    def __init__(self, client: Any, bucket: str, prefix: str = DEFAULT_PREFIX):
        self.client = client
        self.bucket = bucket
        self.prefix = prefix.strip("/")

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        client_factory: Callable[..., Any] | None = None,
    ) -> OriginalStore | None:
        env = os.environ if env is None else env

        def read(name: str) -> str:
            return (env.get(f"OPENRAG_ORIGINALS_S3_{name}") or "").strip()

        bucket = read("BUCKET")
        if not bucket:
            return None
        kwargs: dict[str, Any] = {}
        for name, argument in (
            ("ENDPOINT", "endpoint_url"),
            ("REGION", "region_name"),
            ("ACCESS_KEY_ID", "aws_access_key_id"),
            ("SECRET_ACCESS_KEY", "aws_secret_access_key"),
        ):
            if read(name):
                kwargs[argument] = read(name)
        client = (client_factory or _boto3_client)(**kwargs)
        return cls(client=client, bucket=bucket, prefix=read("PREFIX") or DEFAULT_PREFIX)

    def key_for(self, document_id: str) -> str:
        if not isinstance(document_id, str) or not _DOCUMENT_ID.fullmatch(document_id):
            raise ValueError("not a document id")
        parts = [self.prefix, document_id, OBJECT_NAME]
        return "/".join(part for part in parts if part)

    def uri_for(self, document_id: str) -> str:
        return f"s3://{self.bucket}/{self.key_for(document_id)}"

    async def put(
        self,
        document_id: str,
        content: bytes | str,
        *,
        filename: str,
        mimetype: str,
        source_url: str | None = None,
    ) -> str:
        key = self.key_for(document_id)
        body = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        # User metadata is sent as HTTP headers, which are ASCII: percent-encode.
        metadata = {"filename": quote(filename or "", safe="")}
        if source_url:
            metadata["source-url"] = quote(source_url, safe=":/?&=%#")
        await asyncio.to_thread(
            self.client.put_object,
            Bucket=self.bucket,
            Key=key,
            Body=body,
            ContentType=mimetype or "application/octet-stream",
            Metadata=metadata,
        )
        logger.info(
            "Stored original",
            extra={"document_id": document_id, "bytes": len(body), "bucket": self.bucket},
        )
        return self.uri_for(document_id)

    async def exists(self, document_id: str) -> bool:
        try:
            await asyncio.to_thread(
                self.client.head_object, Bucket=self.bucket, Key=self.key_for(document_id)
            )
        except Exception as error:
            if _is_missing(error):
                return False
            raise
        return True

    async def ensure(
        self,
        document_id: str,
        content: bytes | str,
        *,
        filename: str,
        mimetype: str,
        source_url: str | None = None,
    ) -> bool:
        """Store the original unless it is there already. True when it was written."""
        if await self.exists(document_id):
            return False
        await self.put(
            document_id, content, filename=filename, mimetype=mimetype, source_url=source_url
        )
        return True

    async def delete(self, document_id: str) -> None:
        """Remove a document's original. Removing one that is not there is not an error."""
        key = self.key_for(document_id)
        try:
            await asyncio.to_thread(self.client.delete_object, Bucket=self.bucket, Key=key)
        except Exception as error:
            if not _is_missing(error):
                raise
        logger.info("Removed original", extra={"document_id": document_id, "bucket": self.bucket})

    async def stored_documents(self) -> dict[str, float]:
        """Every document id that has an original here, with the object's age in seconds."""
        from datetime import UTC, datetime

        head = f"{self.prefix}/" if self.prefix else ""

        def walk() -> dict[str, float]:
            now = datetime.now(UTC)
            ages: dict[str, float] = {}
            pages = self.client.get_paginator("list_objects_v2")
            for page in pages.paginate(Bucket=self.bucket, Prefix=head):
                for item in page.get("Contents") or []:
                    parts = item["Key"][len(head) :].split("/")
                    if len(parts) == 2 and parts[1] == OBJECT_NAME:
                        ages[parts[0]] = (now - item["LastModified"]).total_seconds()
            return ages

        return await asyncio.to_thread(walk)

    async def get(self, document_id: str) -> StoredOriginal | None:
        key = self.key_for(document_id)

        def read() -> StoredOriginal:
            found = self.client.get_object(Bucket=self.bucket, Key=key)
            metadata = found.get("Metadata") or {}
            return StoredOriginal(
                content=found["Body"].read(),
                filename=unquote(metadata.get("filename") or "") or document_id,
                mimetype=found.get("ContentType") or "application/octet-stream",
                source_url=unquote(metadata.get("source-url") or ""),
            )

        try:
            return await asyncio.to_thread(read)
        except Exception as error:
            if _is_missing(error):
                return None
            raise


_UNSET: Any = object()
_store: Any = _UNSET


def get_original_store() -> OriginalStore | None:
    """The process-wide store, or None when no bucket is configured."""
    global _store
    if _store is _UNSET:
        _store = OriginalStore.from_env()
    return _store


def reset_original_store() -> None:
    """Forget the cached store (tests, and after a settings change)."""
    global _store
    _store = _UNSET
