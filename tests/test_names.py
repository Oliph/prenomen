"""Name and country-code string handling.

``split_full_name`` came out of the 1.x data loader: splitting a full name is name
logic, not file reading, and the CJK convention it encodes is worth keeping in one
place. ``normalize_countries`` is load-bearing for the frozen prompt -- it decides
the order countries are rendered in -- so its output is pinned here too.
"""

import pytest

from prenomen import split_full_name
from prenomen.names import normalize_countries


def test_splits_on_last_whitespace():
    assert split_full_name("Ada Lovelace") == ("Ada", "Lovelace")
    assert split_full_name("Santiago Ramon y Cajal") == ("Santiago Ramon y", "Cajal")


def test_cjk_name_is_surname_first():
    # No whitespace to split on; the leading character is the surname.
    assert split_full_name("屠呦呦") == ("呦呦", "屠")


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
