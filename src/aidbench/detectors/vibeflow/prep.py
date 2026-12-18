"""VibeFlow AI Slop's text preparation, `clean` of its `pytorch/modeling.py`: NFKC, format
characters dropped, curly quotes folded, a `</think>` block and a chat-style opening line dropped,
bold and heading marks stripped, Cyrillic and Greek look-alikes folded in mostly Latin text,
whitespace collapsed, lowercased.

Copied from vibeflowai/ai-slop@69a0aa0dd53a00dae27df8760af52ca2e9630b59, Apache-2.0. Kept: the
code, unchanged but for annotations and wrapped lines. Left out: the rest of `modeling.py` (the
model is `model.py`). Non-ASCII characters are written as named escapes."""

import re
import sys
import unicodedata

DROP = {c: None for c in range(sys.maxunicode + 1) if unicodedata.category(chr(c)) == "Cf"}
SWAP = str.maketrans(
    {
        "\N{LEFT DOUBLE QUOTATION MARK}": '"',
        "\N{RIGHT DOUBLE QUOTATION MARK}": '"',
        "\N{DOUBLE LOW-9 QUOTATION MARK}": '"',
        "\N{LEFT-POINTING DOUBLE ANGLE QUOTATION MARK}": '"',
        "\N{RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK}": '"',
        "\N{LEFT SINGLE QUOTATION MARK}": "'",
        "\N{RIGHT SINGLE QUOTATION MARK}": "'",
        "\N{SINGLE LOW-9 QUOTATION MARK}": "'",
        "\N{ACUTE ACCENT}": "'",
        "`": "'",
    }
)
TWINS = dict(
    zip(
        "\N{CYRILLIC SMALL LETTER A}\N{CYRILLIC SMALL LETTER IE}\N{CYRILLIC SMALL LETTER O}"
        "\N{CYRILLIC SMALL LETTER ER}\N{CYRILLIC SMALL LETTER ES}\N{CYRILLIC SMALL LETTER U}"
        "\N{CYRILLIC SMALL LETTER HA}\N{CYRILLIC SMALL LETTER BYELORUSSIAN-UKRAINIAN I}"
        "\N{CYRILLIC SMALL LETTER JE}\N{CYRILLIC SMALL LETTER DZE}\N{CYRILLIC SMALL LETTER SHHA}"
        "\N{CYRILLIC SMALL LETTER KOMI DE}\N{CYRILLIC CAPITAL LETTER A}"
        "\N{CYRILLIC CAPITAL LETTER VE}\N{CYRILLIC CAPITAL LETTER IE}"
        "\N{CYRILLIC CAPITAL LETTER KA}\N{CYRILLIC CAPITAL LETTER EM}"
        "\N{CYRILLIC CAPITAL LETTER EN}\N{CYRILLIC CAPITAL LETTER O}"
        "\N{CYRILLIC CAPITAL LETTER ER}\N{CYRILLIC CAPITAL LETTER ES}"
        "\N{CYRILLIC CAPITAL LETTER TE}\N{CYRILLIC CAPITAL LETTER HA}"
        "\N{CYRILLIC CAPITAL LETTER BYELORUSSIAN-UKRAINIAN I}\N{CYRILLIC CAPITAL LETTER JE}"
        "\N{CYRILLIC CAPITAL LETTER DZE}\N{GREEK SMALL LETTER OMICRON}"
        "\N{GREEK SMALL LETTER ALPHA}\N{GREEK SMALL LETTER NU}\N{GREEK SMALL LETTER IOTA}"
        "\N{GREEK CAPITAL LETTER ALPHA}\N{GREEK CAPITAL LETTER BETA}"
        "\N{GREEK CAPITAL LETTER EPSILON}\N{GREEK CAPITAL LETTER ZETA}"
        "\N{GREEK CAPITAL LETTER ETA}\N{GREEK CAPITAL LETTER IOTA}"
        "\N{GREEK CAPITAL LETTER KAPPA}\N{GREEK CAPITAL LETTER MU}\N{GREEK CAPITAL LETTER NU}"
        "\N{GREEK CAPITAL LETTER OMICRON}\N{GREEK CAPITAL LETTER RHO}"
        "\N{GREEK CAPITAL LETTER TAU}\N{GREEK CAPITAL LETTER UPSILON}"
        "\N{GREEK CAPITAL LETTER CHI}",
        "aeopcyxijshdABEKMHOPCTXIJSoaviABEZHIKMNOPTYX",
        strict=True,
    )
)
WORD = re.compile(r"\w+")
TWIN = re.compile("[" + "".join(TWINS) + "]")
OPENER = re.compile(
    r"^\W*(?:(?:okay|ok|alright|sure|certainly|absolutely|of course)\b[,!.]?\s*)?"
    r"(?:here(?:'s| is| are)|below is)\b[^\n]{0,180}[:.!]\s*$",
    re.I,
)
SOLO = re.compile(r"^\W*(?:sure|certainly|absolutely|of course)\b[^\n]{0,60}[:.!]\s*$", re.I)
BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")


def clean(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").translate(DROP).translate(SWAP)
    if "</think>" in t:
        t = t.split("</think>", 1)[1]
    lines = [x.strip() for x in t.split("\n") if x.strip()]
    if len(lines) > 1 and (OPENER.match(lines[0]) or SOLO.match(lines[0])):
        lines = lines[1:]
    t = HEADING.sub("", BOLD.sub(r"\2", "\n".join(lines)))
    if TWIN.search(t):
        letters = [c for c in t if c.isalpha()]
        latin = sum(c.isascii() or c in TWINS for c in letters) >= 0.9 * len(letters)

        def fold(m: re.Match) -> str:
            w = m.group(0)
            if (
                any(c in TWINS for c in w)
                and all(c in TWINS or c.isascii() for c in w)
                and (latin or any(c.isascii() and c.isalpha() for c in w))
            ):
                return "".join(TWINS.get(c, c) for c in w)
            return w

        t = WORD.sub(fold, t)
    return re.sub(r"\s+", " ", t).strip().lower()
