"""The result record: what it reports, and the flat row analysis code reads.

`to_dict` keeps the 1.x TSV column names on purpose, so scripts written against
published output still work. That compatibility is the whole point of the method, so
it is pinned here.
"""

import pytest

from prenomen.models import DictMatch, Gender, ReasoningCode
from prenomen.results import CORE_COLUMNS, GenderResult, NameQuery, Verdict


def result(**over):
    kwargs = dict(
        first_name="Marie",
        last_name="Curie",
        gender=Gender.FEMALE,
        confidence=0.97,
        reasoning_code=ReasoningCode.DICT_BYPASS,
        decided_by=Verdict.DICTIONARY,
        countries=("FR", "PL"),
        dict_matches=(
            DictMatch(source="wgnd", gender=Gender.FEMALE, frequency=0.9712, found=True),
            DictMatch(source="naampy", found=False),
        ),
        dict_gender=Gender.FEMALE,
        dict_confidence=0.97,
    )
    kwargs.update(over)
    return GenderResult(**kwargs)


# -- NameQuery -------------------------------------------------------------


def test_a_query_normalises_its_name_and_countries():
    query = NameQuery("  Marie ", " Curie ", countries="pl;FR")
    assert (query.first_name, query.last_name) == ("Marie", "Curie")
    assert query.countries == ("FR", "PL")


def test_a_missing_last_name_is_valid():
    # Single-token names exist; only the first name is required.
    assert NameQuery("Aristotle").last_name == ""
    assert NameQuery("Aristotle", None).last_name == ""


@pytest.mark.parametrize("bad", ["", "   ", None, 5, [], {}])
def test_a_blank_first_name_is_refused(bad):
    with pytest.raises(ValueError, match="first_name"):
        NameQuery(bad)


# -- to_dict ---------------------------------------------------------------


def test_the_flat_row_uses_the_1x_column_names():
    row = result().to_dict()
    assert row["gender"] == "female"
    assert row["llm_confidence"] == 0.97
    assert row["reasoning_code"] == "dict_bypass"
    assert row["dict_bypass"] is True


def test_a_dictionary_column_pair_per_source_in_order():
    row = result().to_dict()
    assert row["wgnd_gender"] == "female"
    assert row["wgnd_freq"] == "0.9712"  # four places, as the TSV had
    # A source that did not match still gets its columns, so the header is stable.
    assert row["naampy_gender"] == "" and row["naampy_freq"] == ""


def test_a_match_without_a_frequency_leaves_the_frequency_blank():
    row = result(
        dict_matches=(DictMatch(source="s", gender=Gender.MALE, found=True),)
    ).to_dict()
    assert row["s_gender"] == "male" and row["s_freq"] == ""


def test_a_model_answered_row_is_not_marked_bypassed():
    row = result(decided_by=Verdict.MODEL, reasoning_code=ReasoningCode.AMBIGUOUS).to_dict()
    assert row["dict_bypass"] is False
    assert row["reasoning_code"] == "ambiguous"


def test_a_mapping_record_travels_with_the_row():
    row = result(record={"author_id": "A003", "note": "x"}).to_dict()
    assert row["author_id"] == "A003" and row["note"] == "x"


def test_the_core_fields_win_over_a_clashing_record_key():
    # extra_columns behaved this way in 1.x: the result is the authority on itself.
    row = result(record={"first_name": "Fake", "gender": "male"}).to_dict()
    assert row["first_name"] == "Marie" and row["gender"] == "female"


def test_a_record_that_is_not_a_mapping_is_left_out_of_the_row():
    row = result(record=object()).to_dict()
    assert "record" not in row


def test_asking_for_columns_restricts_and_fills():
    # csv.DictWriter with fixed fieldnames must never raise on a missing key.
    row = result().to_dict(columns=["author_id", "gender", "wgnd_freq"])
    assert row == {"author_id": "", "gender": "female", "wgnd_freq": "0.9712"}


def test_core_columns_are_the_order_to_dict_emits():
    row = result(record={}).to_dict()
    assert [c for c in row if c in CORE_COLUMNS] == list(CORE_COLUMNS)


# -- errors ----------------------------------------------------------------


def error_result():
    return result(
        gender=Gender.NOT_RETRIEVABLE,
        confidence=0.0,
        reasoning_code=None,
        decided_by=Verdict.ERROR,
        error="RuntimeError: 503",
        exception=RuntimeError("503"),
    )


def test_an_error_result_reports_itself_as_not_ok():
    assert error_result().ok is False
    assert result().ok is True


def test_an_error_row_has_no_reasoning_code():
    # ReasoningCode is serialised into the request schema, so it must not gain an
    # ERROR member; absence is how an error is spelled instead.
    assert error_result().to_dict()["reasoning_code"] == ""
    assert error_result().to_dict()["error"] == "RuntimeError: 503"


def test_an_error_row_keeps_the_dictionary_evidence_it_did_have():
    # Whatever the dictionaries said is still worth recording when the model failed.
    assert error_result().to_dict()["wgnd_gender"] == "female"


def test_raise_for_error_re_raises_the_original_exception():
    with pytest.raises(RuntimeError, match="503"):
        error_result().raise_for_error()


def test_raise_for_error_without_an_exception_still_raises():
    with pytest.raises(RuntimeError, match="gone"):
        result(decided_by=Verdict.ERROR, error="gone").raise_for_error()


def test_raise_for_error_returns_a_good_result_so_it_can_be_chained():
    good = result()
    assert good.raise_for_error() is good


def test_the_exception_is_kept_off_the_repr():
    # A traceback object in every repr would make a million-row log unreadable.
    assert "exception" not in repr(error_result())
