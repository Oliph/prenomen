"""Name and country-code string handling.

Pure string work, no third-party imports, so this module stays cheap to import.
``split_full_name`` is the one piece of the 1.x data loader that was worth keeping:
splitting a full name is name logic, not file reading, and the CJK convention it
encodes would otherwise be re-derived by every caller with a single name column.
"""

import re

# Two letters in a row, in any script. A given name without them ("J.", "M.-A.",
# "J P") is initials only and says nothing about gender.
_TWO_LETTERS = re.compile(r"[^\W\d_]{2}")


def _is_cjk_char(ch: str) -> bool:
    return (
        "一" <= ch <= "鿿"  # CJK Unified Ideographs
        or "㐀" <= ch <= "䶿"  # CJK Extension A
        or "\U00020000" <= ch <= "\U0002a6df"  # CJK Extension B
        or "぀" <= ch <= "ヿ"  # Hiragana, Katakana
        or "가" <= ch <= "힯"  # Hangul syllables
    )


def _is_cjk_name(s: str) -> bool:
    """True when the string is entirely CJK unified ideographs (so, no spaces)."""
    return all(
        "一" <= ch <= "鿿"  # CJK Unified Ideographs
        or "㐀" <= ch <= "䶿"  # CJK Extension A
        or "\U00020000" <= ch <= "\U0002a6df"  # CJK Extension B
        for ch in s
    )


def is_initials_only(first_name: str) -> bool:
    """True when a given name is only initials ("J.", "J. P.", "M.-A.").

    A single CJK character is a complete given name, not an initial, so any CJK
    character makes this False. A blank name is not "initials" either.
    """
    if not isinstance(first_name, str) or not first_name.strip():
        return False
    if any(_is_cjk_char(ch) for ch in first_name):
        return False
    return _TWO_LETTERS.search(first_name) is None


# Lower-case words that start a surname when they come right before it: "van der
# Waals", "de la Cruz", "dos Santos", "von Neumann", "ibn Sina".
_PARTICLES = frozenset({
    "van", "von", "vom", "zu", "zum", "zur", "der", "den", "ter", "ten", "het", "op",
    "de", "del", "della", "dei", "degli", "delle", "dal", "dalla", "di", "da", "do",
    "das", "dos", "du", "des", "le", "la", "lo", "les", "st", "ste", "san", "santa",
    "bin", "ibn", "al", "el", "ben", "mac",
})
# Conjunctions joining two surnames: "Ramón y Cajal", "Silva e Souza", "Puig i Cadafalch".
_CONJUNCTIONS = frozenset({"y", "e", "i"})

# Chinese two-character surnames, simplified and traditional. Without spaces, the
# first character is otherwise taken as the whole surname.
_CJK_COMPOUND_SURNAMES = frozenset({
    "欧阳", "歐陽", "司马", "司馬", "上官", "诸葛", "諸葛", "东方", "東方", "皇甫",
    "尉迟", "尉遲", "公孙", "公孫", "慕容", "长孙", "長孫", "宇文", "司徒", "夏侯",
    "轩辕", "軒轅", "令狐", "钟离", "鍾離", "端木", "独孤", "獨孤", "南宫", "南宮",
    "西门", "西門", "呼延", "澹台", "濮阳", "濮陽", "申屠", "太史", "公冶", "赫连",
    "赫連", "闻人", "聞人", "万俟", "萬俟",
})


def _initial(token: str) -> bool:
    return _TWO_LETTERS.search(token) is None


# A field holding several people: "Strandberg, G.W.; Lewis, S.N.".
_MULTI_SEPARATORS = (";", "；")
_COMMAS = (",", "，")
_COMMA_RE = re.compile("[,，]")

# Comma segments that are not part of a name. Matched with dots and spaces removed
# and case ignored, except MD: "Md." is the usual abbreviation of Mohammad
# ("Rahman, Md."), so only the capitalised degree is dropped.
_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "phd"})
_MD = frozenset({"MD", "M.D.", "M.D", "M. D."})
# Catalogue dates: "1822-", "1822-1890", "-1890", "b. 1950", "d. 1890", "fl. 1650".
_DATE = re.compile(
    r"^(?:(?:b|d|fl|born|died)\.?\s*)?-?\d{3,4}\??(?:\s*[-–]\s*(?:\d{3,4}\??)?)?\.?$",
    re.IGNORECASE,
)


def _is_suffix_or_date(segment: str) -> bool:
    if segment in _MD:
        return True
    if segment.replace(".", "").replace(" ", "").lower() in _SUFFIXES:
        return True
    return _DATE.match(segment) is not None


def is_multi_person(first_name: str, last_name: str = "") -> bool:
    """True when either name holds a ";" (or "；"): several people in one field."""
    return any(
        isinstance(part, str) and any(sep in part for sep in _MULTI_SEPARATORS)
        for part in (first_name, last_name)
    )


def first_given_word(first_name: str) -> str | None:
    """The first word of a multi-word given name that can carry gender, or None.

    Skips initials and surname particles: "J. Robert" gives "Robert", "Luis Manuel"
    gives "Luis". Words are split on whitespace only, so "Jean-Pierre" is one word
    and gives None, as does any single-word name. Used by the dictionary lookup as
    its last resort, after the full name and the whole first name have missed.
    """
    if not isinstance(first_name, str):
        return None
    tokens = first_name.split()
    if len(tokens) < 2:
        return None
    for token in tokens:
        if _initial(token) or token.lower().rstrip(".") in _PARTICLES:
            continue
        return token
    return None


def split_full_name(full: str) -> tuple[str, str] | None:
    """Split a single full-name string into (first, last), or None if unusable.

    Two library-catalogue conventions are read first; a string with neither a comma
    nor a semicolon is split exactly as in 2.1.0 (see below).

    * **Several people.** A ";" (or "；") inside the string, as in "Strandberg,
      G.W.; Lewis, S.N.", means the field holds more than one person. The string is
      returned whole as the first name, ``(full, "")``, never None, so a table
      runner keeps the row; the engine answers it as ``Verdict.INPUT``. Leading and
      trailing semicolons are dropped first and do not count.
    * **"Surname, Given".** The string is cut at commas (also "，"). Segments that
      are only a suffix (Jr, Sr, II, III, IV, PhD; MD or M.D. in capitals, so the
      "Md." abbreviating Mohammad is kept) or a date ("1822-", "1822-1890",
      "b. 1950") are dropped. Then:

      - one segment left: split as a name without commas ("John Smith, Jr." gives
        ("John", "Smith"));
      - two: ("Given", "Surname"), each kept whole ("Soto Rueda, Leidy Milena"
        gives ("Leidy Milena", "Soto Rueda"));
      - three or more: taken as several people ("Smith, J., Brown, K."), returned
        as the segments joined by "; " in the first name, so they get the same
        INPUT verdict as a semicolon list.

    None is returned only for a blank or non-string input, as in 2.1.0: a string
    left with nothing usable (";", "Jr., 1950") comes back whole as the first name.

    A string without "," "，" or ";" splits before the last word, with three
    corrections, each checked against the given/family split that ORCID records for
    the same people:

    * trailing initials stay with the surname: "Alfonso Cordero F." gives
      ("Alfonso", "Cordero F."), except after a leading particle, where the name is
      surname-first: "De Nicola P" gives ("P", "De Nicola");
    * surname particles join the surname: "Marina van Geenhuizen", "Juan de la
      Cruz", and a conjunction joins two surnames: "Santiago Ramón y Cajal";
    * names written without spaces in CJK scripts are surname-first, so the
      leading character is the surname, or the leading two for a Chinese
      compound surname (欧阳, 司马, ...).

    The first word is never moved into the surname.
    """
    if not isinstance(full, str) or not full.strip():
        return None
    if not any(sep in full for sep in _MULTI_SEPARATORS + _COMMAS):
        return _split_by_words(full)  # the 2.1.0 path, untouched
    # As given, whitespace collapsed: what a string with nothing usable left comes
    # back as, so it stays a row (the engine answers ";" or "," as INPUT).
    whole = " ".join(full.split())
    full = full.strip().strip("".join(_MULTI_SEPARATORS) + " \t\r\n")
    if not full or any(sep in full for sep in _MULTI_SEPARATORS):
        return whole, ""
    segments = [
        seg
        for seg in (" ".join(part.split()) for part in _COMMA_RE.split(full))
        if seg and not _is_suffix_or_date(seg)
    ]
    if not segments:
        return whole, ""
    if len(segments) == 1:
        return _split_by_words(segments[0])
    if len(segments) == 2:
        return segments[1], segments[0]
    return "; ".join(segments), ""


def _split_by_words(full: str) -> tuple[str, str]:
    """The 2.1.0 splitter, for a non-blank string without commas or semicolons."""
    tokens = full.split()
    if len(tokens) == 1:
        full = tokens[0]
        if _is_cjk_name(full):
            if len(full) >= 3 and full[:2] in _CJK_COMPOUND_SURNAMES:
                return full[2:], full[:2]
            return full[1:], full[0]
        return full, ""
    s = len(tokens) - 1  # index of the first surname word
    while s > 1 and _initial(tokens[s]):
        s -= 1
    if s < len(tokens) - 1 and tokens[0].lower().rstrip(".") in _PARTICLES:
        # "De Nicola P", "Degli Esposti A": a particle first and initials last is a
        # surname followed by the initials of the given name.
        return " ".join(tokens[s + 1:]), " ".join(tokens[: s + 1])
    while s > 1:
        word = tokens[s - 1].lower().rstrip(".")
        if word in _PARTICLES:
            s -= 1
        elif word in _CONJUNCTIONS and s > 2:
            s -= 2
        else:
            break
    return " ".join(tokens[:s]), " ".join(tokens[s:])


def normalize_countries(raw) -> tuple[str, ...]:
    """Normalise country affiliations to a sorted tuple of upper-case codes.

    Accepts the ``"FR;PL"`` string a table column holds, or any sequence of codes,
    because requiring ``.split(";")`` at every call site buys nothing. Anything else
    reads as "no countries".

    The trim/upper/dedupe/sort is load-bearing: the rendered prompt joins this tuple
    in order, and the golden fixtures in tests/fixtures pin that text.
    """
    if raw is None:
        return ()
    if isinstance(raw, str):
        parts = raw.split(";")
    elif isinstance(raw, (list, tuple, set, frozenset)):
        parts = [p for p in raw if isinstance(p, str)]
    else:
        return ()
    return tuple(sorted({c.strip().upper() for c in parts if c and c.strip()}))



# Built-in wordings of the country line; any other string is a free-text label.
COUNTRY_LABELS = ("affiliation", "country")


def _one_line(value) -> str:
    """Collapse all whitespace, so a value cannot add a prompt line of its own."""
    return " ".join(str(value).split())


def normalize_country_label(raw) -> str | None:
    """A built-in or free-text country label; None means "use the default"."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not _one_line(raw):
        raise ValueError(
            f"country_label must be one of {list(COUNTRY_LABELS)} or non-empty "
            f"free text, got {raw!r}"
        )
    return _one_line(raw)


def normalize_context(raw) -> tuple[tuple[str, str], ...]:
    """Normalise prompt context to ordered ``(label, value)`` pairs.

    Accepts a mapping or a sequence of pairs. A missing value (None, blank, or the
    NaN of an empty table cell) drops its pair rather than rendering "nan".
    """
    out = []
    for item in (raw.items() if hasattr(raw, "items") else raw or ()):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"context entries must be (label, value) pairs, got {item!r}")
        label, value = item
        if not isinstance(label, str) or not _one_line(label):
            raise ValueError(f"context labels must be non-empty strings, got {label!r}")
        if value is None or (isinstance(value, float) and value != value):  # NaN
            continue
        if value := _one_line(value):
            out.append((_one_line(label), value))
    return tuple(out)
