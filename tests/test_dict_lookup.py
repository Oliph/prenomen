"""Tests for the dictionary loaders and the multi-source lookup.

The two loaders decide what evidence every record is scored against, and the
lookup decides the output column order, so both are pinned here against small
files written to tmp_path. No network, no real dictionary.
"""

import gzip
from unittest.mock import patch

import pytest

from prenomen import dict_lookup
from prenomen.dict_lookup import (
    MultiDBLookup,
    _load_counts,
    _load_wgnd,
)
from prenomen.dictionaries import DictionarySpec
from prenomen.models import Gender


def counts_cfg(**over):
    cfg = {"separator": ",", "name_col": "name", "male_col": "male",
           "female_col": "female"}
    cfg.update(over)
    return cfg


def wgnd_cfg(**over):
    cfg = {"separator": ",", "name_col": "name", "gender_col": "gender",
           "freq_col": "wgt", "country_col": "code"}
    cfg.update(over)
    return cfg


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


# -- counts loader --------------------------------------------------------


def test_rows_repeating_a_name_are_summed_not_overwritten(tmp_path):
    # Electoral-roll and census extracts carry one row per name per region or year.
    # Taking the last row instead of the sum would score a name on one region alone.
    path = write(tmp_path, "c.csv", "name,male,female\n"
                 "priya,1,9\npriya,1,9\npriya,8,2\n")
    index = _load_counts("s", path, counts_cfg())
    assert index["priya"].gender is Gender.FEMALE
    assert index["priya"].frequency == pytest.approx(20 / 30)


def test_frequency_is_the_dominant_share(tmp_path):
    path = write(tmp_path, "c.csv", "name,male,female\nalan,90,10\nmarie,5,95\n")
    index = _load_counts("s", path, counts_cfg())
    assert (index["alan"].gender, index["alan"].frequency) == (Gender.MALE, 0.9)
    assert (index["marie"].gender, index["marie"].frequency) == (Gender.FEMALE, 0.95)


def test_an_even_split_scores_half_and_cannot_bypass(tmp_path):
    path = write(tmp_path, "c.csv", "name,male,female\nandrea,50,50\n")
    index = _load_counts("s", path, counts_cfg())
    assert index["andrea"].frequency == 0.5


def test_names_with_no_occurrences_are_dropped(tmp_path):
    path = write(tmp_path, "c.csv", "name,male,female\nghost,0,0\nreal,1,0\n")
    index = _load_counts("s", path, counts_cfg())
    assert set(index) == {"real"}


def test_unparseable_counts_read_as_zero_rather_than_failing_the_load(tmp_path):
    path = write(tmp_path, "c.csv", "name,male,female\nalan,abc,10\n")
    index = _load_counts("s", path, counts_cfg())
    assert (index["alan"].gender, index["alan"].frequency) == (Gender.FEMALE, 1.0)


def test_blank_name_rows_never_become_the_name_nan(tmp_path):
    # Regression. pandas 2 renders a null name as the literal string "nan", which
    # would enter the index and answer for Nan, a real given name. pandas 3 drops
    # it. The loader must not depend on which pandas is installed.
    path = write(tmp_path, "c.csv", "name,male,female\nalan,90,10\n,5,95\n")
    index = _load_counts("s", path, counts_cfg())
    assert set(index) == {"alan"}
    assert MultiDBLookup(
        [DictionarySpec(name="s", path=path, format="counts", **counts_cfg())]
    ).query("Nan", "")[0].found is False


def test_names_are_indexed_case_and_whitespace_insensitively(tmp_path):
    path = write(tmp_path, "c.csv", "name,male,female\n  ADA  ,0,100\n")
    assert "ada" in _load_counts("s", path, counts_cfg())


def test_missing_column_is_named_before_the_body_is_read(tmp_path):
    path = write(tmp_path, "c.csv", "name,m,f\nalan,90,10\n")
    with pytest.raises(ValueError, match="'male' is not in the file header"):
        _load_counts("s", path, counts_cfg())


def test_counts_format_without_a_name_column_is_refused(tmp_path):
    path = write(tmp_path, "c.csv", "name,male,female\nalan,90,10\n")
    with pytest.raises(ValueError, match="requires a name_col"):
        _load_counts("s", path, counts_cfg(name_col=None))


# -- wgnd loader ----------------------------------------------------------


def test_only_m_and_f_rows_are_kept(tmp_path):
    # WGND marks unknown with ? and unisex with =; neither is a verdict.
    path = write(tmp_path, "w.csv", "name,code,gender,wgt\n"
                 "alan,GB,M,10\nunknown,GB,?,10\nunisex,GB,=,10\n")
    assert set(_load_wgnd("s", path, wgnd_cfg())) == {"alan"}


def test_weights_are_summed_across_countries(tmp_path):
    path = write(tmp_path, "w.csv", "name,code,gender,wgt\n"
                 "andrea,IT,M,90\nandrea,FR,F,5\nandrea,DE,F,5\n")
    match = _load_wgnd("s", path, wgnd_cfg())["andrea"]
    assert (match.gender, match.frequency) == (Gender.MALE, 0.9)


def test_a_missing_weight_column_counts_each_row_once(tmp_path):
    path = write(tmp_path, "w.csv", "name,code,gender\n"
                 "andrea,IT,M\nandrea,ES,M\nandrea,FR,F\n")
    match = _load_wgnd("s", path, wgnd_cfg(freq_col="wgt"))["andrea"]
    assert (match.gender, match.frequency) == (Gender.MALE, pytest.approx(2 / 3))


def test_blank_wgnd_names_never_become_the_name_nan(tmp_path):
    path = write(tmp_path, "w.csv", "name,code,gender,wgt\nalan,GB,M,10\n,FR,F,50\n")
    assert set(_load_wgnd("s", path, wgnd_cfg())) == {"alan"}


def test_country_filter_restricts_the_global_aggregate_too(tmp_path):
    # The filter is the user saying "only these countries exist for me", so the
    # fallback aggregate must not smuggle the excluded ones back in.
    path = write(tmp_path, "w.csv", "name,code,gender,wgt\n"
                 "andrea,IT,M,90\nandrea,FR,F,10\n")
    match = _load_wgnd("s", path, wgnd_cfg(country_filter=["FR"]))["andrea"]
    assert (match.gender, match.frequency) == (Gender.FEMALE, 1.0)


# -- country-aware lookup -------------------------------------------------


@pytest.fixture
def andrea(tmp_path):
    """andrea is male in Italy and female nearly everywhere else."""
    path = write(tmp_path, "w.csv", "name,code,gender,wgt\n"
                 "andrea,IT,M,90\nandrea,FR,F,40\nandrea,GB,F,40\n")
    return _load_wgnd("s", path, wgnd_cfg(country_aware=True))


def test_the_records_own_country_beats_the_global_dominant(andrea):
    assert andrea("andrea", "andrea smith", ["IT"]).gender is Gender.MALE
    assert andrea("andrea", "andrea smith", ["FR"]).gender is Gender.FEMALE


def test_no_overlap_falls_back_to_the_global_dominant(andrea):
    # JP is not in the file at all: better the worldwide verdict than no evidence.
    assert andrea("andrea", "andrea smith", ["JP"]).gender is Gender.MALE


def test_a_record_without_countries_uses_the_global_aggregate(andrea):
    for countries in (None, []):
        match = andrea("andrea", "andrea smith", countries)
        assert (match.gender, match.frequency) == (Gender.MALE, pytest.approx(90 / 170))


def test_country_codes_are_normalised_before_matching(andrea):
    assert andrea("andrea", "andrea smith", [" it ", "it"]).gender is Gender.MALE


def test_an_unknown_name_matches_nothing_in_either_branch(andrea):
    assert andrea("nobody", "nobody smith", ["IT"]) is None
    assert andrea("nobody", "nobody smith", None) is None


# -- MultiDBLookup --------------------------------------------------------


def counts_spec(name, path, **over):
    return DictionarySpec(name=name, path=path, format="counts", **counts_cfg(**over))


def two_sources(tmp_path):
    first = write(tmp_path, "first.csv", "name,male,female\nada,0,100\n")
    second = write(tmp_path, "second.csv", "name,male,female\nada lovelace,100,0\n")
    return [counts_spec("alpha", first), counts_spec("beta", second)]


def test_loaded_sources_keep_the_given_order_which_fixes_the_columns(tmp_path):
    specs = two_sources(tmp_path)
    assert MultiDBLookup(specs).loaded_sources == ["alpha", "beta"]
    assert MultiDBLookup(specs[::-1]).loaded_sources == ["beta", "alpha"]


def test_the_full_name_key_is_preferred_over_the_first_name_key(tmp_path):
    # A dictionary indexed on whole names must win over one indexed on given names,
    # since the whole name is the more specific evidence.
    path = write(tmp_path, "d.csv", "name,male,female\n"
                 "ada,0,100\nada lovelace,100,0\n")
    lookup = MultiDBLookup([counts_spec("s", path)])
    assert lookup.query("Ada", "Lovelace")[0].gender is Gender.MALE
    assert lookup.query("Ada", "")[0].gender is Gender.FEMALE


def test_queries_are_case_and_whitespace_insensitive(tmp_path):
    lookup = MultiDBLookup(two_sources(tmp_path))
    assert lookup.query("  ADA  ", " Lovelace ")[1].gender is Gender.MALE


def test_a_query_without_a_last_name_is_allowed(tmp_path):
    lookup = MultiDBLookup(two_sources(tmp_path))
    assert lookup.query("Ada")[0].gender is Gender.FEMALE


def test_every_loaded_source_answers_exactly_once(tmp_path):
    results = MultiDBLookup(two_sources(tmp_path)).query("Grace", "Hopper")
    assert [m.source for m in results] == ["alpha", "beta"]
    assert all(m.found is False and m.gender is None for m in results)


def test_no_dictionaries_loads_nothing_and_answers_nothing():
    lookup = MultiDBLookup()
    assert lookup.loaded_sources == []
    assert lookup.query("Ada", "Lovelace") == []


def test_the_same_name_twice_is_refused(tmp_path):
    specs = two_sources(tmp_path)
    clashing = [specs[0], DictionarySpec(**{**vars(specs[1]), "name": "alpha"})]
    with pytest.raises(ValueError, match="listed twice"):
        MultiDBLookup(clashing)


# -- loading policy -------------------------------------------------------


def test_parsing_is_deferred_until_the_first_query(tmp_path):
    # Loading the real dictionaries costs minutes and gigabytes, so constructing a
    # lookup must not pay it. Validation still happens up front.
    calls = []
    real = dict_lookup._FORMATS["counts"]

    def counting(*args, **kwargs):
        calls.append(args[0])
        return real(*args, **kwargs)

    lookup = MultiDBLookup([counts_spec("s", write(
        tmp_path, "d.csv", "name,male,female\nada,0,100\n"))])
    with patch.dict(dict_lookup._FORMATS, {"counts": counting}):
        assert calls == []
        lookup.query("Ada", "")
        assert calls == ["s"]
        lookup.query("Ada", "")
        assert calls == ["s"]  # loaded once, not per query


def test_preload_parses_in_the_constructor(tmp_path):
    calls = []
    real = dict_lookup._FORMATS["counts"]
    spec = counts_spec("s", write(tmp_path, "d.csv", "name,male,female\nada,0,100\n"))
    with patch.dict(dict_lookup._FORMATS,
                    {"counts": lambda *a, **k: (calls.append(a[0]), real(*a, **k))[1]}):
        MultiDBLookup([spec], preload=True)
    assert calls == ["s"]


def test_a_dictionary_with_a_missing_file_stops_the_run():
    # Continuing would drop a corpus-scale run to LLM-only: slower, less accurate
    # and more expensive, with nothing but a warning to show for it.
    spec = DictionarySpec(name="wgnd", path="/does/not/exist.csv", name_col="name")
    with pytest.raises(ValueError) as excinfo:
        MultiDBLookup([spec])
    assert "/does/not/exist.csv" in str(excinfo.value)
    assert "prenomen-dicts get wgnd" in str(excinfo.value)


def test_an_unknown_format_is_refused_when_the_spec_is_built():
    with pytest.raises(ValueError, match="unknown format"):
        DictionarySpec(name="s", path="/tmp/x.csv", format="bogus", name_col="name")


def test_an_empty_file_stops_the_run_before_anything_is_parsed(tmp_path):
    path = write(tmp_path, "empty.csv", "")
    with pytest.raises(ValueError, match="not in the header"):
        MultiDBLookup([counts_spec("s", path)])


def test_a_parse_failure_names_the_source_and_the_path(tmp_path):
    # The loaders raise pandas' own errors, whose messages ("No columns to parse
    # from file") name neither source nor path.
    path = write(tmp_path, "d.csv", "name,male,female\nada,0,100\n")
    lookup = MultiDBLookup([counts_spec("s", path)])
    with patch.dict(dict_lookup._FORMATS,
                    {"counts": lambda *a, **k: (_ for _ in ()).throw(
                        ValueError("No columns to parse from file"))}):
        with pytest.raises(ValueError) as excinfo:
            lookup.query("Ada", "")
    assert "could not be read" in str(excinfo.value)
    assert "'s'" in str(excinfo.value) and path in str(excinfo.value)


def test_a_misconfigured_column_stops_the_run_naming_the_column(tmp_path):
    path = write(tmp_path, "d.csv", "name,male,female\nada,0,100\n")
    with pytest.raises(ValueError, match="Dictionary 's'.*'wrong'"):
        MultiDBLookup([counts_spec("s", path, male_col="wrong")])


def test_a_gzipped_dictionary_is_validated_through_the_gzip(tmp_path):
    # naampy ships as .csv.gz, so the header check has to decompress to see columns.
    path = tmp_path / "d.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("name,male,female\nada,0,100\n")
    assert MultiDBLookup([counts_spec("s", str(path))]).query("Ada", "")[0].gender \
        is Gender.FEMALE
    with pytest.raises(ValueError, match="not in the header"):
        MultiDBLookup([counts_spec("s", str(path), male_col="wrong")])


def test_a_home_relative_path_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    write(tmp_path, "d.csv", "name,male,female\nada,0,100\n")
    lookup = MultiDBLookup([counts_spec("s", "~/d.csv")])
    assert lookup.query("Ada", "")[0].gender is Gender.FEMALE


# -- 2.2.0: first-word fallback ------------------------------------------------


def test_a_multi_word_first_name_falls_back_to_its_first_word(tmp_path):
    path = write(tmp_path, "d.csv", "name,male,female\nluis,99,1\nrobert,98,2\n")
    lookup = MultiDBLookup([counts_spec("s", path)])
    match = lookup.query("Luis Manuel", "Cervantes")[0]
    assert (match.gender, match.fallback_key) == (Gender.MALE, "luis")
    # initials and particles are skipped
    assert lookup.query("J. Robert", "Smith")[0].fallback_key == "robert"


def test_full_and_first_name_hits_win_over_the_fallback(tmp_path):
    path = write(tmp_path, "d.csv", "name,male,female\n"
                 "luis,99,1\nluis manuel,10,90\nana luis smith,0,100\n")
    lookup = MultiDBLookup([counts_spec("s", path)])
    first = lookup.query("Luis Manuel", "Cervantes")[0]
    assert (first.gender, first.fallback_key) == (Gender.FEMALE, None)
    full = lookup.query("Ana Luis", "Smith")[0]
    assert (full.frequency, full.fallback_key) == (1.0, None)


def test_single_and_hyphenated_names_do_not_fall_back(tmp_path):
    path = write(tmp_path, "d.csv", "name,male,female\njean,99,1\n")
    lookup = MultiDBLookup([counts_spec("s", path)])
    assert lookup.query("Jean-Pierre", "Dupont")[0].found is False
    assert lookup.query("Jeanne", "Dupont")[0].found is False


def test_the_fallback_does_not_mutate_the_shared_index_entry(tmp_path):
    path = write(tmp_path, "d.csv", "name,male,female\nluis,99,1\n")
    lookup = MultiDBLookup([counts_spec("s", path)])
    assert lookup.query("Luis Manuel")[0].fallback_key == "luis"
    assert lookup.query("Luis")[0].fallback_key is None


def test_each_source_falls_back_on_its_own(tmp_path):
    a = write(tmp_path, "a.csv", "name,male,female\nluis manuel,99,1\n")
    b = write(tmp_path, "b.csv", "name,male,female\nluis,99,1\n")
    lookup = MultiDBLookup([counts_spec("a", a), counts_spec("b", b)])
    first, second = lookup.query("Luis Manuel", "Cervantes")
    assert (first.found, first.fallback_key) == (True, None)
    assert (second.found, second.fallback_key) == (True, "luis")


def test_the_country_aware_wgnd_index_falls_back_too(tmp_path):
    path = write(tmp_path, "w.csv", "name,code,gender,wgt\n"
                 "andrea,IT,M,90\nandrea,FR,F,40\nandrea,GB,F,40\n")
    spec = DictionarySpec(name="w", path=path, format="wgnd", country_aware=True,
                          **wgnd_cfg())
    lookup = MultiDBLookup([spec])
    for countries, gender in ((["IT"], Gender.MALE), (["FR"], Gender.FEMALE),
                              (None, Gender.MALE)):
        match = lookup.query("Andrea Giulia", "Rossi", countries)[0]
        assert (match.gender, match.fallback_key) == (gender, "andrea")
