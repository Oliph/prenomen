"""Name and country-code string handling.

``split_full_name`` came out of the 1.x data loader: splitting a full name is name
logic, not file reading, and the CJK convention it encodes is worth keeping in one
place. ``normalize_countries`` is load-bearing for the frozen prompt -- it decides
the order countries are rendered in -- so its output is pinned here too.
"""

import pytest

from prenomen import is_initials_only, split_full_name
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
