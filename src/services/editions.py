"""Which edition of a document is the latest one a library holds.

A publisher may issue the same document again and again: a directive every year, a policy with
each review. All editions stay in the library, and a search finds passages of any of them.
Whoever loads the documents says which belong together:

- ``metadata.family``: the same text for every edition of one document
- ``metadata.edition``: its year or version number, as people write it
- ``metadata.edition_order``: only if ``edition`` does not sort as a number

The date alone does not tell: a site may put up its whole archive on one day. So the edition
decides, and the date only between editions without a number. Documents without a family are
left alone; nothing is guessed from their names.
"""

from __future__ import annotations

from typing import Any


def _number(value: object) -> float | None:
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _rank(file: dict[str, Any]) -> tuple[bool, float, str]:
    meta = file["metadata"]
    number = _number(meta.get("edition_order") or meta.get("edition"))
    return (number is not None, number or 0.0, str(file.get("modified_time") or ""))


def _same_edition(a: tuple[bool, float, str], b: tuple[bool, float, str]) -> bool:
    return a[:2] == b[:2] if a[0] else a == b


def mark_editions(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add ``latest_edition`` (true or false) and, to an older one, ``newer_edition``: the name
    of the latest. One edition may be several documents, such as two languages."""
    families: dict[str, list[dict[str, Any]]] = {}
    for file in files:
        meta = file.get("metadata")
        family = meta.get("family") if isinstance(meta, dict) else None
        if isinstance(family, str) and family.strip():
            families.setdefault(family.strip().casefold(), []).append(file)
    for members in families.values():
        latest = max(members, key=_rank)
        for file in members:
            file["latest_edition"] = _same_edition(_rank(file), _rank(latest))
            if not file["latest_edition"]:
                file["newer_edition"] = latest.get("filename") or ""
    return files
