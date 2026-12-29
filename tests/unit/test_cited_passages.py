"""A source the assistant names by passage id comes back as its document."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from services.cited_passages import name_cited_passages

PASSAGE = "a4d26868017c0ccffe2efe50_czJLcOEZza5CLin2Fg051s4a_1_27"
OTHER = "a4d26868017c0ccffe2efe50_czJLcOEZza5CLin2Fg051s4a_1_99"


def _cited(name):
    return {"filename": name, "text": "", "score": 0, "page": None, "mimetype": None}


def _client(hits):
    client = MagicMock()
    client.search = AsyncMock(return_value={"hits": {"hits": hits}})
    return client


def _hit(passage, page=20, name="ECL Guidelines.pdf"):
    source = {"filename": name, "page": page, "text": "Stage 3 ...", "mimetype": "application/pdf"}
    return {"_id": passage, "_source": source}


@pytest.mark.asyncio
async def test_a_passage_id_becomes_its_document_and_page():
    client = _client([_hit(PASSAGE)])
    (source,) = await name_cited_passages([_cited(PASSAGE)], client, "docs")
    assert source["filename"] == "ECL Guidelines.pdf"
    assert (source["page"], source["text"]) == (20, "Stage 3 ...")
    assert client.search.call_args.kwargs["index"] == "docs"


@pytest.mark.asyncio
async def test_several_ids_in_one_citation_and_repeats():
    client = _client([_hit(PASSAGE), _hit(OTHER, page=27)])
    cited = [_cited(f"{PASSAGE}, {OTHER}"), _cited(OTHER)]
    named = await name_cited_passages(cited, client, "docs")
    assert [(s["filename"], s["page"]) for s in named] == [
        ("ECL Guidelines.pdf", 20),
        ("ECL Guidelines.pdf", 27),
    ]


@pytest.mark.asyncio
async def test_a_passage_the_person_cannot_read_is_left_out():
    assert await name_cited_passages([_cited(PASSAGE)], _client([]), "docs") == []


@pytest.mark.asyncio
async def test_document_names_and_retrieved_passages_stay_as_they_are():
    client = _client([])
    sources = [_cited("Policy_2024_1_2.pdf"), {**_cited(PASSAGE), "text": "retrieved"}]
    assert await name_cited_passages(sources, client, "docs") == sources
    client.search.assert_not_called()


@pytest.mark.asyncio
async def test_a_failed_lookup_never_costs_the_answer():
    client = MagicMock()
    client.search = AsyncMock(side_effect=RuntimeError("down"))
    assert await name_cited_passages([_cited(PASSAGE), _cited("A.pdf")], client, "docs") == [
        _cited("A.pdf")
    ]
