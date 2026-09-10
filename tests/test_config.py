"""YAML configuration: every mistake a config file can contain.

`from_config` is the one place a user hand-edits, so a typo here is the likeliest
mistake there is. All of them must arrive as ValueError, naming the file, so a caller
can report one actionable line instead of a traceback.
"""

from pathlib import Path

import pytest
import yaml

from prenomen import Prenomen
from prenomen.config import config_to_kwargs, load_yaml, require, section
from prenomen.dictionaries import DictionarySpec

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

GOOD = {
    "model": {"name": "stub"},
    "api": {"base_url": "http://stub/v1", "api_key": "x"},
    "parameters": {"temperature": 0.1},
}


def write(tmp_path, body, name="c.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(body) if isinstance(body, dict) else body,
                    encoding="utf-8")
    return path


# -- load_yaml / require / section ----------------------------------------


def test_a_missing_config_file_names_the_path(tmp_path):
    missing = tmp_path / "nope.yaml"
    with pytest.raises(ValueError, match="Config file not found"):
        load_yaml(missing)


def test_invalid_yaml_names_the_file(tmp_path):
    path = write(tmp_path, "model:\n  name: [unclosed\n")
    with pytest.raises(ValueError, match="is not valid YAML"):
        load_yaml(path)


def test_an_empty_config_is_reported_as_such(tmp_path):
    path = write(tmp_path, "")
    with pytest.raises(ValueError, match="an empty file"):
        load_yaml(path)


def test_a_config_that_is_not_a_mapping_is_reported(tmp_path):
    path = write(tmp_path, "- one\n- two\n")
    with pytest.raises(ValueError, match="expected a YAML mapping, found list"):
        load_yaml(path)


def test_require_walks_a_dotted_path_and_names_what_is_missing():
    assert require({"a": {"b": 1}}, "a.b", "f.yaml") == 1
    with pytest.raises(ValueError, match="missing required `a.c` setting"):
        require({"a": {"b": 1}}, "a.c", "f.yaml")
    with pytest.raises(ValueError, match="missing required `a.b.c` setting"):
        require({"a": {"b": 1}}, "a.b.c", "f.yaml")


def test_section_treats_a_commented_out_block_as_no_settings():
    assert section({"parameters": None}, "parameters", "f.yaml") == {}
    assert section({}, "parameters", "f.yaml") == {}


def test_section_refuses_a_block_that_is_not_settings():
    with pytest.raises(ValueError, match="must be a block of settings, found list"):
        section({"api": ["a"]}, "api", "f.yaml")


# -- config_to_kwargs ------------------------------------------------------


def test_a_config_without_a_model_name_names_it():
    with pytest.raises(ValueError, match="missing required `model.name`"):
        config_to_kwargs({"api": {"base_url": "http://x/v1"}}, "c.yaml")


def test_a_config_without_an_api_section_shows_the_shape():
    with pytest.raises(ValueError, match="needs an `api:` section"):
        config_to_kwargs({"model": {"name": "m"}}, "c.yaml")


def test_an_unknown_inference_setting_is_named_not_ignored():
    cfg = {**GOOD, "inference": {"max_wrokers": 4}}
    with pytest.raises(ValueError, match=r"unknown `inference:` setting\(s\) \['max_wrokers'\]"):
        config_to_kwargs(cfg, "c.yaml")


def test_inference_settings_become_constructor_arguments():
    cfg = {**GOOD, "inference": {"max_workers": 4, "dict_bypass_threshold": 0.9,
                                 "cache_size": 10, "preload": False}}
    kwargs = config_to_kwargs(cfg, "c.yaml")
    assert kwargs["max_workers"] == 4
    assert kwargs["dict_bypass_threshold"] == 0.9
    assert kwargs["cache_size"] == 10


def test_a_dictionary_name_stays_a_name_and_a_mapping_becomes_a_spec():
    cfg = {**GOOD, "dictionaries": [
        "wgnd",
        {"name": "mine", "path": "/tmp/x.tsv", "format": "counts", "name_col": "n"},
    ]}
    dicts = config_to_kwargs(cfg, "c.yaml")["dictionaries"]
    assert dicts[0] == "wgnd"
    assert isinstance(dicts[1], DictionarySpec) and dicts[1].name == "mine"


def test_a_dictionaries_block_that_is_not_a_list_shows_the_shape():
    with pytest.raises(ValueError, match="must be a list of names or specs"):
        config_to_kwargs({**GOOD, "dictionaries": {"wgnd": {}}}, "c.yaml")


def test_a_dictionary_spec_with_an_unknown_key_names_its_position():
    cfg = {**GOOD, "dictionaries": [{"name": "m", "path": "/x", "name_col": "n",
                                     "bogus": 1}]}
    with pytest.raises(ValueError, match=r"dictionaries\[0\]"):
        config_to_kwargs(cfg, "c.yaml")


def test_no_dictionaries_is_allowed():
    assert config_to_kwargs(GOOD, "c.yaml")["dictionaries"] == []


def test_prompt_settings_become_constructor_arguments():
    cfg = {**GOOD, "prompt": {"country_label": "country",
                              "context_labels": {"nat": "Nationality"}}}
    kwargs = config_to_kwargs(cfg, "c.yaml")
    assert kwargs["country_label"] == "country"
    assert kwargs["context_labels"] == {"nat": "Nationality"}


def test_no_prompt_section_leaves_the_published_defaults():
    kwargs = config_to_kwargs(GOOD, "c.yaml")
    assert "country_label" not in kwargs and "context_labels" not in kwargs


def test_an_unknown_prompt_setting_is_named_not_ignored():
    with pytest.raises(ValueError, match=r"unknown `prompt:` setting\(s\) \['label'\]"):
        config_to_kwargs({**GOOD, "prompt": {"label": "country"}}, "c.yaml")


# -- from_config -----------------------------------------------------------


def test_from_config_builds_an_equivalent_object(tmp_path):
    path = write(tmp_path, {**GOOD, "inference": {"max_workers": 3}})
    built = Prenomen.from_config(path, client=object())
    direct = Prenomen(model="stub", base_url="http://stub/v1", api_key="x",
                      max_workers=3, parameters={"temperature": 0.1},
                      client=object())
    assert built._model == direct._model
    assert built._max_workers == direct._max_workers == 3
    assert built._parameters == direct._parameters


def test_keyword_arguments_override_the_file(tmp_path):
    path = write(tmp_path, {**GOOD, "inference": {"max_workers": 3}})
    assert Prenomen.from_config(path, max_workers=7, client=object())._max_workers == 7


def test_a_broken_config_names_the_file(tmp_path):
    path = write(tmp_path, "model:\n  name: [unclosed\n")
    with pytest.raises(ValueError, match=str(path.name)):
        Prenomen.from_config(path)


def test_the_shipped_example_config_is_valid():
    # It is the thing users copy, and it names every dictionary, so a rename in the
    # registry that this file did not follow shows up here.
    kwargs = config_to_kwargs(load_yaml(EXAMPLES / "prenomen.yaml"),
                              "examples/prenomen.yaml")
    assert kwargs["model"] and kwargs["base_url"]
    assert kwargs["dictionaries"] == ["wgnd", "chinese_pinyin", "chinese_cn", "naampy"]


def test_a_config_for_name_countries_reaches_the_prompt(tmp_path):
    from conftest import StubClient

    path = write(tmp_path, {**GOOD, "prompt": {
        "country_label": "country",
        "context_labels": {"nationality": "The author's nationality"},
    }})
    stub = StubClient()
    p = Prenomen.from_config(path, client=stub)
    p.infer("Andrea", "Rossi", countries="IT", context={"nationality": "FR"})
    assert "associated with the following country/countries: IT." in stub.calls[0]
    assert "\n    The author's nationality: FR.\n" in stub.calls[0]
