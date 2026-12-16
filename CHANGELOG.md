# Changelog

## 2.2.0

Name handling for bibliographic input at OpenAlex scale. Version 2.1.0 is unchanged and remains the version behind the published results. 2.2.0 changes results for names that contain a comma, a semicolon or a multi-word given name. The prompt template and the response schema are unchanged.

### `split_full_name` reads "Surname, Given"

The string is cut at commas, including the full-width "，". Segments that are only a suffix or a date are dropped:
- the suffixes Jr, Sr, II, III, IV and PhD, in any case;
- MD and M.D., but only in capitals, because "Md." abbreviates Mohammad;
- dates such as "1822-", "1822-1890" and "b. 1950".

Then:
- One segment left: split as before. "John Smith, Jr." gives `("John", "Smith")`.
- Two segments: surname first, each kept whole. "Soto Rueda, Leidy Milena" gives `("Leidy Milena", "Soto Rueda")`. A given part that is only initials, as in "Баймурзаева, Л.Г.", reaches the initials guard.
- Three or more segments: taken as several people. "Smith, J., Brown, K." gives `("Smith; J.; Brown; K.", "")`.

A string without ",", "，" or ";" splits exactly as in 2.1.0. `tests/fixtures/split_regression_v2_1_0.tsv` pins this on 5,000 synthetic names split by the v2.1.0 tag; `scripts/make_split_regression_fixture.py` builds the file.

`split_full_name` returns None only for blank input. A string with nothing usable left, such as ";", comes back whole as the first name, so a table runner keeps the row.

### Several people in one field are an INPUT verdict

A first or last name that contains ";" (or "；") is answered `not retrievable`:
- `decided_by=Verdict.INPUT`;
- `reasoning_code=insufficient_data`;
- no dictionary lookup and no model call.

The check runs in the engine for every caller, and `skip_initials=False` does not turn it off. A field such as "Strandberg, G.W.; Lewis, S.N." comes back from `split_full_name` with the semicolon in the first name.

No new reasoning code was added: `ReasoningCode` is part of the request schema, which is frozen against the paper. `prenomen.is_multi_person` exposes the test.

### First-word fallback in the dictionary lookup

Each dictionary is tried in this order:
1. the full name;
2. the whole first name;
3. only when the first name has several words, its first word that is neither an initial nor a particle. "Luis Manuel" gives "luis", and "J. Robert" gives "robert". A hyphenated name such as "Jean-Pierre" is one word.

This applies to the plain indexes and to the country-aware WGND index alike, and each dictionary falls back independently. `prenomen.first_given_word` exposes the rule.

A match found through the fallback carries the word in the new field **`DictMatch.fallback_key`**; it is `None` otherwise. `GenderResult.to_dict()` gains the column **`dict_fallback_key`**, which holds that word when any dictionary matched through the fallback and is empty otherwise. It comes after `error` in `CORE_COLUMNS` and `Prenomen.columns()`. An output file written by 2.1.0 has one column fewer, so do not resume it with 2.2.0.

Fallback matches feed the bypass gate like any other match. The gold set has 666,176 ORCID/Wikidata authors, and the counts below use the four shipped dictionaries at a threshold of 0.85, with no model (`scripts/measure_fallback_bypass.py`):

| | rows | accuracy |
|---|---:|---:|
| bypass with the 2.1.0 lookup | 427,012 | 99.17% |
| new bypass, reached through the fallback | 170,091 | 99.39% |
| bypass with the 2.2.0 lookup | 594,811 | 99.24% |
| lost bypass: another source's fallback match lowered the confidence, so the row goes to the model | 2,292 | 97.34% under the 2.1.0 lookup |

194,104 rows have at least one fallback match, and the dictionary verdict on those rows is 96.33% accurate whatever its confidence. Fallback bypasses are as accurate as the existing ones, so they are not held back from the gate.
