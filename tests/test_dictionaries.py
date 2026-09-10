"""Tests for the dictionary registry, the resolved directory and the header check.

Nothing here touches the network. Since the registry now carries the reader settings
that used to live in a YAML config, it is the single place a shipped dictionary is
described, and the consistency of that description is what these check.
"""

import gzip
import pathlib

import pytest

from prenomen.dictionaries import (
    ALL_DICTIONARIES,
    DICTIONARIES,
    ENV_VAR,
    check_header,
    dictionary_dir,
    spec,
)



def test_every_reader_column_is_a_column_the_registry_declares():
    """The registry is now the single source of truth for a shipped dictionary.

    In 1.x the file id and expected columns lived here while the way to read them
    lived in config/pipeline.yaml, and two tests existed to check the halves agreed.
    With both in one place the stronger property is checkable directly: a loader must
    never be pointed at a column the download validation does not require.
    """
    for source in DICTIONARIES:
        declared = DICTIONARIES[source]["columns"]
        for column in spec(source).required_columns:
            assert column in declared, f"{source}: reads {column!r}, declares {declared}"


def test_every_registry_entry_builds_a_usable_spec():
    for source, entry in DICTIONARIES.items():
        built = spec(source, "/somewhere")
        assert built.name == source
        assert built.path.endswith(entry["filename"])
        assert built.separator == entry["separator"]
        assert built.format in ("wgnd", "counts")


def test_all_dictionaries_is_every_registry_key_in_order():
    assert ALL_DICTIONARIES == tuple(DICTIONARIES)


def test_the_dictionary_directory_prefers_an_explicit_argument(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "from_env"))
    assert dictionary_dir(tmp_path / "explicit") == tmp_path / "explicit"
    assert dictionary_dir() == tmp_path / "from_env"


def test_the_dictionary_directory_falls_back_to_xdg(tmp_path, monkeypatch):
    # With no env var and no 1.x checkout to honour, a fresh install gets the XDG
    # location -- the same place `prenomen-dicts get` writes to.
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.chdir(tmp_path)
    assert dictionary_dir() == tmp_path / "share" / "prenomen" / "dictionaries"


def test_an_existing_1x_directory_is_still_honoured(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.chdir(tmp_path)
    legacy = tmp_path / "data" / "dictionaries"
    legacy.mkdir(parents=True)
    (legacy / DICTIONARIES["wgnd"]["filename"]).write_text("x")
    assert dictionary_dir() == pathlib.Path("data/dictionaries")


@pytest.mark.parametrize(
    "source,header",
    [
        ("wgnd", "name,code,gender,wgt\nmarie,FR,F,1\n"),
        ("chinese_pinyin", "PinyinName\tMale\tFemale\tRatio\njianmin\t18462\t2089\t0.9\n"),
        ("naampy", "state,birth_year,first_name,n_female,n_male\nbihar,1990,priya,7,0\n"),
    ],
)
def test_header_check_accepts_the_real_shapes(tmp_path, source, header):
    """Compression is decided by the registry filename, not the path being read:
    the caller checks a `.part` sidecar whose own suffix says nothing."""
    entry = DICTIONARIES[source]
    path = tmp_path / (entry["filename"] + ".part")
    if entry["filename"].endswith(".gz"):
        path.write_bytes(gzip.compress(header.encode()))
    else:
        path.write_text(header)
    check_header(path, entry)  # does not raise


def test_header_check_names_the_missing_columns(tmp_path):
    path = tmp_path / "wgnd.csv"
    path.write_text("name,country,gender\nmarie,FR,F\n")
    with pytest.raises(ValueError) as excinfo:
        check_header(path, DICTIONARIES["wgnd"])
    assert "'code'" in str(excinfo.value)
    assert "'wgt'" in str(excinfo.value)


def test_header_check_catches_a_truncated_html_error_page(tmp_path):
    """A proxy or outage can hand back HTML with a 200; it must not reach pandas."""
    path = tmp_path / "PinyinGender.txt"
    path.write_text("<!DOCTYPE html><html><head><title>502</title></head>\n")
    with pytest.raises(ValueError, match="does not look like the expected file"):
        check_header(path, DICTIONARIES["chinese_pinyin"])
