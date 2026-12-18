"""Authentic v1's text preparation, `canonical3` of its `data/canonical.py`, the form its canon-2
run reads at inference: Greek and Cyrillic look-alikes folded back to Latin in a text that shows
the homoglyph attack, then canon-2: one line, NFKC, quotes, dashes, list markers, markup,
pictographs and symbols dropped or folded, spacing around punctuation fixed, lowercased, the
closing punctuation dropped.

Copied from mrgeorge/authentic@d669c114a69977234266874a5eb44ec510257f0f, Apache-2.0. Kept:
`canonical2`, `fold_lookalikes`, `canonical3` and the patterns they use, unchanged but for wrapped
lines. Left out: canon-1 (`canonical`, `drop_titles`) and `training_view`. Non-ASCII characters
are written as escapes."""

import re
import unicodedata

_INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad\ufe0e\ufe0f]")
_SINGLE_QUOTES = str.maketrans(dict.fromkeys("\u2018\u2019\u201a\u201b\u2032\u00b4", "'"))
_DOUBLE_QUOTES = re.compile('["\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb]')
_MARKUP = re.compile(r"[`*]|\[\d{1,3}\]_?")
# An apostrophe inside a word stays; one that opens or closes a quotation goes.
_QUOTE_MARK = re.compile(r"(?<!\w)'+|'+(?!\w)")
_SYMBOLS = re.compile("[\u2022\u00b7\u25aa\u25cf\u25e6\u2023\u00ae\u00a9\ufffd|]")
_HYPHEN = re.compile("[\u2010-\u2013\u2212]")
_STOP_NO_SPACE = re.compile(r"([a-z0-9][.!?])([A-Z][a-z])")
_BEFORE_PUNCT = re.compile(r" +([,.;:!?%)\]])")
_AFTER_OPEN = re.compile(r"([(\[]) +")
_REPEATED = re.compile(r"([.!?,])(?:\s*\1)+")

# On one line a list marker, a spaced dash and an em dash look alike, so all three become a space.
_DASH = re.compile(r"(?<!\S)(?:[-*+\u2010-\u2013\u2212]+|#{1,6})(?!\S)|[\u2014\u2015]+|--+")
_NUMBERING = re.compile(r"(?<!\S)\d{1,2}[.)](?=\s)")
# Some public corpora are tokenized: "do n't", "company 's".
_CLITIC = re.compile(r" (n't|'(?:s|t|re|ve|ll|d|m))(?!\w)", re.IGNORECASE)


def canonical2(text: str) -> str:
    t = _INVISIBLE.sub("", " ".join(text.split()))
    t = " ".join(unicodedata.normalize("NFKC", t).translate(_SINGLE_QUOTES).split())
    t = _NUMBERING.sub(" ", _DASH.sub(" ", t))
    t = _CLITIC.sub(r"\1", " ".join(t.split()))
    t = _QUOTE_MARK.sub("", _DOUBLE_QUOTES.sub("", _MARKUP.sub("", t)))
    t = "".join(" " if unicodedata.category(c) in ("So", "Sk") else c for c in t)
    t = _HYPHEN.sub("-", _SYMBOLS.sub(" ", t))
    t = _STOP_NO_SPACE.sub(r"\1 \2", " ".join(t.split()))
    t = _REPEATED.sub(r"\1", t)
    t = _AFTER_OPEN.sub(r"\1", _BEFORE_PUNCT.sub(r"\1", t))
    return " ".join(t.lower().rstrip(" .!?,;:").lstrip(" .!?,;:").split())


# Greek and Cyrillic letters that render like Latin ones: the homoglyph attack (RAID) swaps them
# into words.
_LOOKALIKE = {
    **dict(
        zip(
            "\N{CYRILLIC SMALL LETTER A}\N{CYRILLIC SMALL LETTER IE}"
            "\N{CYRILLIC SMALL LETTER BYELORUSSIAN-UKRAINIAN I}\N{CYRILLIC SMALL LETTER JE}"
            "\N{CYRILLIC SMALL LETTER O}\N{CYRILLIC SMALL LETTER ER}\N{CYRILLIC SMALL LETTER ES}"
            "\N{CYRILLIC SMALL LETTER U}\N{CYRILLIC SMALL LETTER HA}\N{CYRILLIC SMALL LETTER DZE}"
            "\N{CYRILLIC SMALL LETTER KOMI DE}\N{CYRILLIC SMALL LETTER SHHA}"
            "\N{CYRILLIC SMALL LETTER QA}\N{CYRILLIC SMALL LETTER WE}"
            "\N{CYRILLIC SMALL LETTER PALOCHKA}",
            "aeijopcyxsdhqwl",
            strict=True,
        )
    ),
    **dict(
        zip(
            "\N{CYRILLIC CAPITAL LETTER A}\N{CYRILLIC CAPITAL LETTER VE}"
            "\N{CYRILLIC CAPITAL LETTER IE}\N{CYRILLIC CAPITAL LETTER KA}"
            "\N{CYRILLIC CAPITAL LETTER EM}\N{CYRILLIC CAPITAL LETTER EN}"
            "\N{CYRILLIC CAPITAL LETTER O}\N{CYRILLIC CAPITAL LETTER ER}"
            "\N{CYRILLIC CAPITAL LETTER ES}\N{CYRILLIC CAPITAL LETTER TE}"
            "\N{CYRILLIC CAPITAL LETTER HA}\N{CYRILLIC CAPITAL LETTER U}"
            "\N{CYRILLIC CAPITAL LETTER BYELORUSSIAN-UKRAINIAN I}\N{CYRILLIC CAPITAL LETTER JE}"
            "\N{CYRILLIC CAPITAL LETTER DZE}\N{CYRILLIC CAPITAL LETTER QA}"
            "\N{CYRILLIC CAPITAL LETTER WE}",
            "ABEKMHOPCTXYIJSQW",
            strict=True,
        )
    ),
    **dict(
        zip(
            "\N{GREEK CAPITAL LETTER ALPHA}\N{GREEK CAPITAL LETTER BETA}"
            "\N{GREEK CAPITAL LETTER EPSILON}\N{GREEK CAPITAL LETTER ZETA}"
            "\N{GREEK CAPITAL LETTER ETA}\N{GREEK CAPITAL LETTER IOTA}"
            "\N{GREEK CAPITAL LETTER KAPPA}\N{GREEK CAPITAL LETTER MU}"
            "\N{GREEK CAPITAL LETTER NU}\N{GREEK CAPITAL LETTER OMICRON}"
            "\N{GREEK CAPITAL LETTER RHO}\N{GREEK CAPITAL LETTER TAU}"
            "\N{GREEK CAPITAL LETTER UPSILON}\N{GREEK CAPITAL LETTER CHI}",
            "ABEZHIKMNOPTYX",
            strict=True,
        )
    ),
    **dict(
        zip(
            "\N{GREEK SMALL LETTER OMICRON}\N{GREEK SMALL LETTER IOTA}"
            "\N{GREEK SMALL LETTER NU}\N{GREEK SMALL LETTER ALPHA}\N{GREEK SMALL LETTER RHO}"
            "\N{GREEK SMALL LETTER KAPPA}\N{GREEK SMALL LETTER UPSILON}",
            "oivapku",
            strict=True,
        )
    ),
}
_FOLD = str.maketrans(_LOOKALIKE)
_WORD = re.compile(r"\w+")
_LATIN = re.compile("[A-Za-z]")
_GREEK_CYRILLIC = re.compile("[\u0370-\u03ff\u0400-\u04ff\u0500-\u052f]")
MIN_MIXED_WORDS = 2
# Of a text's words. Legitimate text in our data peaks at 3.9% (physics notation such as
# "K\N{GREEK SMALL LETTER ALPHA}"); RAID's attacked texts start at 58%.
MIN_MIXED_SHARE = 0.10


def fold_lookalikes(text: str) -> str:
    """Greek and Cyrillic look-alikes back to Latin, in a text that shows the homoglyph attack.

    The sign is words that mix Latin letters with look-alikes: at least MIN_MIXED_WORDS of them and
    MIN_MIXED_SHARE of the text's words. Real text almost never mixes scripts inside a word. Then
    each word made only of Latin letters and look-alikes is folded, and genuine Greek or Cyrillic
    words, which have other letters of their script, are left as they are. Any other text comes
    back unchanged.
    """
    words = _WORD.findall(text)
    mixed = sum(1 for w in words if _LATIN.search(w) and any(c in _LOOKALIKE for c in w))
    if mixed < MIN_MIXED_WORDS or mixed < MIN_MIXED_SHARE * len(words):
        return text

    def fold(m: re.Match) -> str:
        folded = m.group(0).translate(_FOLD)
        # A Greek or Cyrillic letter with no Latin twin left over means a genuine word in that
        # script.
        return m.group(0) if _GREEK_CYRILLIC.search(folded) else folded

    return _WORD.sub(fold, text)


def canonical3(text: str) -> str:
    """canon-2 after `fold_lookalikes`. On text without the attack it equals canon-2 exactly."""
    return canonical2(fold_lookalikes(text))
