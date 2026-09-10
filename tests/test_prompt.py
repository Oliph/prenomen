"""The prompt is the experiment, so its exact text is pinned to fixture files.

A prompt change alters what the model answers, which makes results from before and
after the change incomparable. These tests do not judge the wording; they make an
edit to the template visible in the diff rather than silently changing every run.

To adopt an intentional change, regenerate the fixtures:

    python -c "import tests.test_prompt as t; t.regenerate()"
"""

from pathlib import Path

import pytest

from prenomen.models import DictMatch, Gender
from prenomen.prompt import build_prompt_template

FIXTURES = Path(__file__).parent / "fixtures"

MATCHES = [
    DictMatch(source="wgnd", gender=Gender.MALE, frequency=0.62, found=True),
    DictMatch(source="chinese_pinyin", gender=Gender.FEMALE, frequency=0.71, found=True),
    DictMatch(source="no_frequency", gender=Gender.MALE, frequency=None, found=True),
]

CASES = {
    "prompt_llm_only.txt": dict(
        first_name="Ada", last_name="Lovelace", dict_matches=[], countries=()
    ),
    "prompt_dicts_and_countries.txt": dict(
        first_name="Andrea",
        last_name="Rossi",
        dict_matches=MATCHES,
        countries=("FR", "IT"),
    ),
    "prompt_dicts_no_country.txt": dict(
        first_name="Andrea", last_name="Rossi", dict_matches=MATCHES, countries=()
    ),
}

# The configurable context, added after the published runs. These fixtures pin the
# new modes; the three above pin the default, which must not move.
CONTEXT_CASES = {
    "prompt_country_label_country.txt": dict(
        CASES["prompt_dicts_and_countries.txt"], country_label="country", context=()
    ),
    "prompt_country_label_custom.txt": dict(
        CASES["prompt_dicts_and_countries.txt"],
        country_label="The author's country of birth",
        context=(),
    ),
    "prompt_extra_context.txt": dict(
        CASES["prompt_dicts_and_countries.txt"],
        country_label="country",
        context=(("Nationality", "FR"), ("Language of publication", "Italian")),
    ),
}


def regenerate():
    template = build_prompt_template()
    for name, kwargs in {**CASES, **CONTEXT_CASES}.items():
        (FIXTURES / name).write_text(template.render(**kwargs), encoding="utf-8")


@pytest.mark.parametrize("fixture", CASES)
def test_rendered_prompt_matches_its_fixture(fixture):
    rendered = build_prompt_template().render(**CASES[fixture])
    assert rendered == (FIXTURES / fixture).read_text(encoding="utf-8")


def test_no_branch_leaves_a_run_of_blank_lines():
    # Jinja's default whitespace handling used to leave seven of these per prompt,
    # which is tokens paid for on every single request.
    for kwargs in CASES.values():
        assert "\n\n\n" not in build_prompt_template().render(**kwargs)


def test_a_match_without_a_frequency_still_gets_its_own_line():
    rendered = build_prompt_template().render(**CASES["prompt_dicts_no_country.txt"])
    assert "\n    - no_frequency: male\n" in rendered
    assert "\n    - wgnd: male (frequency ratio: 0.62)\n" in rendered


def test_countries_reach_the_prompt_only_when_present():
    with_countries = build_prompt_template().render(
        **CASES["prompt_dicts_and_countries.txt"]
    )
    without = build_prompt_template().render(**CASES["prompt_dicts_no_country.txt"])
    assert "affiliated with institution(s) in: FR, IT" in with_countries
    assert "affiliated with" not in without


def test_template_ships_inside_the_package():
    # build_prompt_template() resolves the template relative to the package, so a
    # wheel that omitted the .j2 file would fail on the first record, not at import.
    import prenomen

    packaged = Path(prenomen.__file__).parent / "templates" / "gender_prompt.j2"
    assert packaged.is_file()


def test_the_live_call_path_renders_the_frozen_text(monkeypatch):
    """The fixtures prove the template is unchanged; this proves `infer` still uses it.

    A redesign can leave the template untouched and still change the prompt by passing
    the variables differently: countries in the wrong order, matches that were not
    filtered to the ones that were found, a name stripped at a different point. So
    this drives a real ``infer`` through a recording client, with the dictionary
    matches from the fixture injected, and compares the prompt actually sent against
    that same fixture byte for byte.
    """
    from conftest import StubClient
    from prenomen import Prenomen

    case = CASES["prompt_dicts_and_countries.txt"]
    # One source that found nothing, to prove the call path filters on `found` -- the
    # lookup always returns an entry per dictionary, matched or not.
    returned = [*MATCHES, DictMatch(source="absent", found=False)]

    stub = StubClient()
    p = Prenomen(model="m", base_url="http://stub/v1", api_key="x", client=stub,
                 dict_bypass_threshold=0.0, cache_size=0)
    monkeypatch.setattr(p._lookup, "query", lambda *a, **k: returned)

    # Countries given unsorted and in mixed case; the fixture expects "FR, IT".
    p.infer(f"  {case['first_name']} ", f"{case['last_name']} ",
            countries=["it", "FR", "it"])

    expected = (FIXTURES / "prompt_dicts_and_countries.txt").read_text(encoding="utf-8")
    assert stub.calls[0] == expected


def test_the_live_call_path_renders_a_name_with_no_dictionary_evidence(monkeypatch):
    from conftest import StubClient
    from prenomen import Prenomen

    stub = StubClient()
    p = Prenomen(model="m", base_url="http://stub/v1", api_key="x", client=stub)
    monkeypatch.setattr(p._lookup, "query", lambda *a, **k: [])
    p.infer("Ada", "Lovelace")
    expected = (FIXTURES / "prompt_llm_only.txt").read_text(encoding="utf-8")
    assert stub.calls[0] == expected


# -- configurable context --------------------------------------------------


@pytest.mark.parametrize("fixture", CONTEXT_CASES)
def test_a_context_mode_matches_its_fixture(fixture):
    rendered = build_prompt_template().render(**CONTEXT_CASES[fixture])
    assert rendered == (FIXTURES / fixture).read_text(encoding="utf-8")


@pytest.mark.parametrize("fixture", CASES)
def test_the_explicit_defaults_render_the_published_text(fixture):
    # Passing the new variables at their defaults must be indistinguishable from
    # not passing them: that is what keeps old and new runs comparable.
    for label in ("affiliation", None):
        rendered = build_prompt_template().render(
            **CASES[fixture], country_label=label, context=()
        )
        assert rendered == (FIXTURES / fixture).read_text(encoding="utf-8")


def test_the_country_mode_replaces_the_affiliation_sentence():
    rendered = build_prompt_template().render(
        **CONTEXT_CASES["prompt_country_label_country.txt"]
    )
    assert ("\n    The author is associated with the following country/countries: "
            "FR, IT.\n") in rendered
    assert "affiliated with" not in rendered
    assert "soft hint for regional naming conventions" in rendered


def test_a_free_text_label_is_printed_before_the_codes():
    rendered = build_prompt_template().render(
        **CONTEXT_CASES["prompt_country_label_custom.txt"]
    )
    assert "\n    The author's country of birth: FR, IT.\n" in rendered
    assert "affiliated with" not in rendered


def test_extra_context_renders_one_line_each_in_the_order_given():
    rendered = build_prompt_template().render(
        **CONTEXT_CASES["prompt_extra_context.txt"]
    )
    first = rendered.index("\n    Nationality: FR.\n")
    second = rendered.index("\n    Language of publication: Italian.\n")
    assert first < second
    reversed_order = build_prompt_template().render(
        **dict(CONTEXT_CASES["prompt_extra_context.txt"],
               context=(("Language of publication", "Italian"), ("Nationality", "FR")))
    )
    assert (reversed_order.index("Language of publication")
            < reversed_order.index("Nationality: FR"))


def test_extra_context_renders_without_countries():
    rendered = build_prompt_template().render(
        **CASES["prompt_dicts_no_country.txt"], context=(("Nationality", "FR"),)
    )
    assert "\n    Nationality: FR.\n" in rendered
    assert "soft hint" not in rendered


def test_a_label_without_countries_renders_nothing():
    rendered = build_prompt_template().render(
        **CASES["prompt_dicts_no_country.txt"], country_label="country", context=()
    )
    expected = (FIXTURES / "prompt_dicts_no_country.txt").read_text(encoding="utf-8")
    assert rendered == expected


def test_no_context_mode_leaves_a_run_of_blank_lines():
    for kwargs in CONTEXT_CASES.values():
        assert "\n\n\n" not in build_prompt_template().render(**kwargs)


def test_the_live_call_path_renders_the_context_fixture(monkeypatch):
    """As for the frozen text: `infer` must send exactly the pinned new-mode prompt.

    The context keys go through the engine's ``context_labels``, and a missing value
    is dropped, so this also proves the relabelling and the filtering happen before
    the render, not in some other order.
    """
    from conftest import StubClient
    from prenomen import Prenomen

    stub = StubClient()
    p = Prenomen(model="m", base_url="http://stub/v1", api_key="x", client=stub,
                 dict_bypass_threshold=0.0, cache_size=0,
                 context_labels={"nat": "Nationality"})
    monkeypatch.setattr(p._lookup, "query", lambda *a, **k: MATCHES)
    p.infer("Andrea", "Rossi", countries="IT;FR", country_label="country",
            context={"nat": "FR", "birthplace": None,
                     "Language of publication": "Italian"})
    expected = (FIXTURES / "prompt_extra_context.txt").read_text(encoding="utf-8")
    assert stub.calls[0] == expected
