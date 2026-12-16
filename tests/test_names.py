"""Name and country-code string handling.

``split_full_name`` came out of the 1.x data loader: splitting a full name is name
logic, not file reading, and the CJK convention it encodes is worth keeping in one
place. ``normalize_countries`` is load-bearing for the frozen prompt -- it decides
the order countries are rendered in -- so its output is pinned here too.
"""

import pytest

import csv
from pathlib import Path

from prenomen import first_given_word, is_initials_only, is_multi_person, split_full_name
from prenomen.names import normalize_countries


def test_splits_on_last_whitespace():
    assert split_full_name("Ada Lovelace") == ("Ada", "Lovelace")
    assert split_full_name("Ana Isabel Boullón") == ("Ana Isabel", "Boullón")
    assert split_full_name("María De Fátima Freitas") == ("María De Fátima", "Freitas")


@pytest.mark.parametrize(
    "full,expected",
    [
        ("Marina Van Geenhuizen", ("Marina", "Van Geenhuizen")),
        ("Johannes van der Waals", ("Johannes", "van der Waals")),
        ("Juan de la Cruz", ("Juan", "de la Cruz")),
        ("Eus J.w. Van Someren", ("Eus J.w.", "Van Someren")),
        ("Santiago Ramon y Cajal", ("Santiago", "Ramon y Cajal")),
        ("Ana Silva e Souza", ("Ana", "Silva e Souza")),
    ],
)
def test_particles_and_conjunctions_join_the_surname(full, expected):
    assert split_full_name(full) == expected


def test_trailing_initials_stay_with_the_surname():
    assert split_full_name("Alfonso Cordero F.") == ("Alfonso", "Cordero F.")


def test_a_leading_particle_with_trailing_initials_is_surname_first():
    assert split_full_name("De Nicola P") == ("P", "De Nicola")
    assert split_full_name("Degli Esposti A. M.") == ("A. M.", "Degli Esposti")


def test_the_first_word_is_never_moved_into_the_surname():
    assert split_full_name("De Souza") == ("De", "Souza")
    assert split_full_name("Al Gore") == ("Al", "Gore")


def test_cjk_name_is_surname_first():
    # No whitespace to split on; the leading character is the surname.
    assert split_full_name("屠呦呦") == ("呦呦", "屠")


def test_a_chinese_compound_surname_takes_two_characters():
    assert split_full_name("欧阳修文") == ("修文", "欧阳")
    assert split_full_name("欧阳") == ("阳", "欧")  # too short to hold a given name too


@pytest.mark.parametrize("first", ["J.", "J. P.", "M.-A.", "J", "M.p.", "J.-P. M."])
def test_initials_are_recognised(first):
    assert is_initials_only(first)


@pytest.mark.parametrize("first", ["Jo", "Ma.", "Jean-Pierre", "悦", "王 悦", "", "   ", None])
def test_names_and_single_cjk_characters_are_not_initials(first):
    assert not is_initials_only(first)


def test_single_token_keeps_empty_last_name():
    assert split_full_name("Aristotle") == ("Aristotle", "")


def test_blank_is_unusable():
    assert split_full_name("   ") is None
    assert split_full_name(None) is None


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("FR", ("FR",)),
        ("FR;PL", ("FR", "PL")),
        ("pl;fr", ("FR", "PL")),  # sorted, so the prompt text is deterministic
        ("  it ;; IT ", ("IT",)),  # trimmed and deduplicated
        (["FR", "IT"], ("FR", "IT")),
        (["it", " fr ", "FR"], ("FR", "IT")),
        (("PL", "FR"), ("FR", "PL")),
        ("NA", ("NA",)),  # Namibia, not a missing value
        ("", ()),
        (None, ()),
        (123, ()),
    ],
)
def test_country_codes_are_normalised(raw, expected):
    assert normalize_countries(raw) == expected


def test_a_list_and_a_semicolon_string_agree():
    # The two accepted shapes must render the same prompt, or the golden fixtures
    # would pass for one caller and fail for the other.
    assert normalize_countries("it;FR") == normalize_countries(["FR", "IT"])


# -- 2.2.0: commas, semicolons, the first-word fallback ---------------------


@pytest.mark.parametrize("full, expected", [
    ("Karimov, Toghrul", ("Toghrul", "Karimov")),
    ("Soto Rueda, Leidy Milena", ("Leidy Milena", "Soto Rueda")),
    ("Flórez Valdés, Ignacio", ("Ignacio", "Flórez Valdés")),
    ("Núñez de Cáceres, José María, 1822-", ("José María", "Núñez de Cáceres")),
    ("Баймурзаева, Л.Г.", ("Л.Г.", "Баймурзаева")),
    ("INACK NGI, Samuel", ("Samuel", "INACK NGI")),
    ("Elmsheeti, Nadine", ("Nadine", "Elmsheeti")),
    ("  Elmsheeti ,  Nadine  ", ("Nadine", "Elmsheeti")),
    ("Doe，Jane", ("Jane", "Doe")),  # full-width comma
])
def test_surname_comma_given_is_read_surname_first(full, expected):
    assert split_full_name(full) == expected


@pytest.mark.parametrize("full, expected", [
    ("John Smith, Jr.", ("John", "Smith")),
    ("John Smith, jr", ("John", "Smith")),
    ("Smith, John, Sr.", ("John", "Smith")),
    ("Smith, John, III", ("John", "Smith")),
    ("Smith, John, IV", ("John", "Smith")),
    ("House, Gregory, M.D.", ("Gregory", "House")),
    ("House, Gregory, MD", ("Gregory", "House")),
    ("Curie, Marie, PhD", ("Marie", "Curie")),
    ("Curie, Marie, Ph.D.", ("Marie", "Curie")),
    ("Bach, Johann Sebastian, 1685-1750", ("Johann Sebastian", "Bach")),
    ("Bach, Johann Sebastian, b. 1685", ("Johann Sebastian", "Bach")),
    ("Bach, Johann Sebastian, -1750", ("Johann Sebastian", "Bach")),
    ("Smith, John;", ("John", "Smith")),  # a trailing semicolon is not a second person
])
def test_suffix_and_date_segments_are_dropped(full, expected):
    assert split_full_name(full) == expected


def test_md_abbreviating_mohammad_is_kept():
    # "Md." is the usual abbreviation of Mohammad, not the degree.
    assert split_full_name("Rahman, Md.") == ("Md.", "Rahman")
    assert split_full_name("Hossain, Md Abul") == ("Md Abul", "Hossain")


def test_more_than_two_comma_segments_are_several_people():
    first, last = split_full_name("Smith, J., Brown, K.")
    assert (first, last) == ("Smith; J.; Brown; K.", "")
    assert is_multi_person(first, last)


@pytest.mark.parametrize("full", [
    "Strandberg, G.W.; Lewis, S.N.",
    "A. Smith; B. Jones",
    "Smith；Jones",
    ";",
])
def test_semicolon_lists_still_return_a_pair(full):
    # A runner drops rows the splitter returns None for; these must stay as INPUT rows.
    result = split_full_name(full)
    assert result is not None
    assert is_multi_person(*result)


def test_only_blank_input_returns_none():
    assert split_full_name("  ") is None
    assert split_full_name(None) is None
    assert split_full_name(",") == (",", "")  # answered INPUT as initials-only
    assert is_initials_only(",")


def test_initials_after_a_comma_reach_the_initials_guard():
    first, _ = split_full_name("Баймурзаева, Л.Г.")
    assert is_initials_only(first)


def test_is_multi_person_checks_both_names():
    assert is_multi_person("Ann", "Smith; Jones")
    assert is_multi_person("Ann；Bo")
    assert not is_multi_person("Ann", "Smith")
    assert not is_multi_person(None, None)


def test_names_without_commas_or_semicolons_split_as_in_2_1_0():
    # tests/fixtures/split_regression_v2_1_0.tsv holds 5,000 synthetic names split by
    # the v2.1.0 tag (scripts/make_split_regression_fixture.py).
    path = Path(__file__).parent / "fixtures" / "split_regression_v2_1_0.tsv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 5000
    changed = [
        r["full"] for r in rows if split_full_name(r["full"]) != (r["first"], r["last"])
    ]
    assert changed == []


@pytest.mark.parametrize("first, expected", [
    ("J. Robert", "Robert"),
    ("luis manuel", "luis"),
    ("Luis Manuel Cervantes", "Luis"),
    ("de la Maria", "Maria"),
    ("M.-A. Jean", "Jean"),
    ("jean-pierre", None),  # one word
    ("Maria", None),
    ("J. P.", None),
    ("", None),
])
def test_first_given_word(first, expected):
    assert first_given_word(first) == expected
