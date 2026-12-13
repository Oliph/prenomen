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


def split_full_name(full: str) -> tuple[str, str] | None:
    """Split a single full-name string into (first, last), or None if unusable.

    Splits before the last word, with three corrections, each checked against the
    given/family split that ORCID records for the same people:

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
