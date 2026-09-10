"""Name and country-code string handling.

Pure string work, no third-party imports, so this module stays cheap to import.
``split_full_name`` is the one piece of the 1.x data loader that was worth keeping:
splitting a full name is name logic, not file reading, and the CJK convention it
encodes would otherwise be re-derived by every caller with a single name column.
"""


def _is_cjk_name(s: str) -> bool:
    """True when the string is entirely CJK unified ideographs (so, no spaces)."""
    return all(
        "一" <= ch <= "鿿"  # CJK Unified Ideographs
        or "㐀" <= ch <= "䶿"  # CJK Extension A
        or "\U00020000" <= ch <= "\U0002a6df"  # CJK Extension B
        for ch in s
    )


def split_full_name(full: str) -> tuple[str, str] | None:
    """Split a single full-name string into (first, last), or None if unusable.

    Splits on the last whitespace. Names written without spaces in CJK scripts are
    surname-first by convention, so the leading character is taken as the surname.
    """
    if not isinstance(full, str) or not full.strip():
        return None
    full = full.strip()
    parts = full.rsplit(None, 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    if _is_cjk_name(full):
        return full[1:], full[0]
    return full, ""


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
