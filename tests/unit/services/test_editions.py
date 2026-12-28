"""The latest edition is told from what was recorded, never from a guess."""

from services.editions import mark_editions


def _file(name, edition=None, family="Directive", date="", **meta):
    metadata = {"family": family, "edition": edition, **meta} if family else {}
    return {"filename": name, "modified_time": date, "metadata": metadata}


def _latest(files):
    return {f["filename"]: f.get("latest_edition") for f in mark_editions(files)}


def test_the_edition_decides_and_not_the_date_a_site_put_it_up():
    files = [_file("2071", "2071", date="2019-12-30"), _file("2074", "2074", date="2019-12-18")]
    assert _latest(files) == {"2071": False, "2074": True}
    assert files[0]["newer_edition"] == "2074"
    assert "newer_edition" not in files[1]


def test_two_documents_of_the_latest_edition_are_both_latest():
    files = [_file("en", "2082"), _file("ne", "2082"), _file("old", "2081")]
    assert _latest(files) == {"en": True, "ne": True, "old": False}


def test_an_order_can_be_given_for_editions_that_do_not_sort():
    files = [
        _file("spring", "Spring", edition_order="1"),
        _file("autumn", "Autumn", edition_order=2),
    ]
    assert _latest(files) == {"spring": False, "autumn": True}


def test_without_a_number_the_date_decides():
    files = [_file("a", date="2024-01-01"), _file("b", date="2025-01-01")]
    assert _latest(files) == {"a": False, "b": True}


def test_families_do_not_mix_and_the_rest_is_left_alone():
    files = [
        _file("d", "2080"),
        _file("g", "2010", family="Guideline"),
        _file("Policy 2019.pdf", family=None, date="2019-01-01"),
        {"filename": "bare", "metadata": None},
    ]
    assert _latest(files) == {"d": True, "g": True, "Policy 2019.pdf": None, "bare": None}
