"""Sources that an answer names by passage id.

When the assistant answers from the conversation without searching again, the only trace of its
sources is what it wrote: "(Source: <passage id>)". Nobody can open a passage id, so it is looked
up and returned as the document and page it belongs to.
"""

from __future__ import annotations

import re
from typing import Any

from utils.logging_config import get_logger

logger = get_logger(__name__)

# <document id>_<page>_<number>; a document id is long, so an ordinary file name does not match.
_PASSAGE = re.compile(r"[A-Za-z0-9_-]{20,}_\d+_\d+")


def _passages(source: dict[str, Any]) -> list[str]:
    if source.get("text"):
        return []
    parts = [p.strip() for p in str(source.get("filename") or "").split(",")]
    return parts if all(_PASSAGE.fullmatch(p) for p in parts) else []


async def name_cited_passages(
    sources: list[dict[str, Any]], opensearch_client, index: str
) -> list[dict[str, Any]]:
    """The same sources with passage ids replaced by their documents.

    The client is the person's own, so a passage they may not read is not found and left out.
    """
    wanted = list(dict.fromkeys(p for s in sources for p in _passages(s)))
    if not wanted:
        return sources
    found: dict[str, dict[str, Any]] = {}
    try:
        answer = await opensearch_client.search(
            index=index,
            body={
                "size": len(wanted),
                "query": {"ids": {"values": wanted}},
                "_source": ["filename", "page", "text", "mimetype"],
            },
        )
        found = {hit["_id"]: hit["_source"] for hit in answer["hits"]["hits"]}
    except Exception as e:
        logger.warning("Could not look up cited passages", error=str(e))

    named: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in sources:
        passages = _passages(source)
        if not passages:
            named.append(source)
        for passage in passages:
            document = found.get(passage)
            if document and passage not in seen:
                seen.add(passage)
                named.append({**source, **document})
    return named
