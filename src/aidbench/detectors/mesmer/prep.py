"""Mesmer's text preparation, `normalize_text` of its `mesmer_detector.py`: NFC, emoji to names,
invisible characters dropped, fullwidth and math letters folded, Cyrillic and Greek look-alikes
mapped inside Latin text, a `</think>` block and a chat-style first paragraph dropped, lowercased,
whitespace collapsed.

Copied from mesmertech/mesmer-ai-detector-9b@27483f365c703c8706a45a40355f55b8f93f7014 (the same
file in the 4b repo), CC BY-NC-SA 4.0. Kept: the code, unchanged but for the `emoji` import moved
to the top and lines wrapped. Left out: the sentence split of its `analyze`. Non-ASCII characters
are written as named escapes."""

import re
import sys
import unicodedata

import emoji

_BOILERPLATE_STARTS = ("Sure", "Here", "Abstract", "Title", "I'm happy to help", "Certainly")
_INVISIBLE_EXTRA = [
    0x034F,
    0x115F,
    0x1160,
    0x17B4,
    0x17B5,
    0x3164,
    0xFFA0,
    *range(0xFE00, 0xFE10),
    *range(0xE0100, 0xE01F0),
]
_HOMOGLYPHS = {
    "\N{CYRILLIC SMALL LETTER A}": "a",
    "\N{CYRILLIC SMALL LETTER IE}": "e",
    "\N{CYRILLIC SMALL LETTER O}": "o",
    "\N{CYRILLIC SMALL LETTER ER}": "p",
    "\N{CYRILLIC SMALL LETTER ES}": "c",
    "\N{CYRILLIC SMALL LETTER U}": "y",
    "\N{CYRILLIC SMALL LETTER HA}": "x",
    "\N{CYRILLIC SMALL LETTER DZE}": "s",
    "\N{CYRILLIC SMALL LETTER BYELORUSSIAN-UKRAINIAN I}": "i",
    "\N{CYRILLIC SMALL LETTER JE}": "j",
    "\N{CYRILLIC SMALL LETTER KOMI DE}": "d",
    "\N{CYRILLIC SMALL LETTER QA}": "q",
    "\N{CYRILLIC SMALL LETTER WE}": "w",
    "\N{CYRILLIC SMALL LETTER SHHA}": "h",
    "\N{CYRILLIC SMALL LETTER PALOCHKA}": "l",
    "\N{CYRILLIC SMALL LETTER STRAIGHT U}": "y",
    "\N{LATIN SMALL LETTER SCRIPT G}": "g",
    "\N{CYRILLIC CAPITAL LETTER A}": "A",
    "\N{CYRILLIC CAPITAL LETTER VE}": "B",
    "\N{CYRILLIC CAPITAL LETTER IE}": "E",
    "\N{CYRILLIC CAPITAL LETTER KA}": "K",
    "\N{CYRILLIC CAPITAL LETTER EM}": "M",
    "\N{CYRILLIC CAPITAL LETTER EN}": "H",
    "\N{CYRILLIC CAPITAL LETTER O}": "O",
    "\N{CYRILLIC CAPITAL LETTER ER}": "P",
    "\N{CYRILLIC CAPITAL LETTER ES}": "C",
    "\N{CYRILLIC CAPITAL LETTER TE}": "T",
    "\N{CYRILLIC CAPITAL LETTER HA}": "X",
    "\N{CYRILLIC CAPITAL LETTER U}": "Y",
    "\N{CYRILLIC CAPITAL LETTER DZE}": "S",
    "\N{CYRILLIC CAPITAL LETTER BYELORUSSIAN-UKRAINIAN I}": "I",
    "\N{CYRILLIC CAPITAL LETTER JE}": "J",
    "\N{CYRILLIC CAPITAL LETTER SHHA}": "H",
    "\N{CYRILLIC CAPITAL LETTER STRAIGHT U}": "Y",
    "\N{CYRILLIC LETTER PALOCHKA}": "I",
    "\N{CYRILLIC CAPITAL LETTER KOMI DE}": "D",
    "\N{CYRILLIC CAPITAL LETTER QA}": "Q",
    "\N{CYRILLIC CAPITAL LETTER WE}": "W",
    "\N{GREEK SMALL LETTER ALPHA}": "a",
    "\N{GREEK SMALL LETTER EPSILON}": "e",
    "\N{GREEK SMALL LETTER OMICRON}": "o",
    "\N{GREEK SMALL LETTER NU}": "v",
    "\N{GREEK SMALL LETTER RHO}": "p",
    "\N{GREEK SMALL LETTER IOTA}": "i",
    "\N{GREEK SMALL LETTER UPSILON}": "u",
    "\N{GREEK SMALL LETTER KAPPA}": "k",
    "\N{GREEK CAPITAL LETTER ALPHA}": "A",
    "\N{GREEK CAPITAL LETTER BETA}": "B",
    "\N{GREEK CAPITAL LETTER EPSILON}": "E",
    "\N{GREEK CAPITAL LETTER ZETA}": "Z",
    "\N{GREEK CAPITAL LETTER ETA}": "H",
    "\N{GREEK CAPITAL LETTER IOTA}": "I",
    "\N{GREEK CAPITAL LETTER KAPPA}": "K",
    "\N{GREEK CAPITAL LETTER MU}": "M",
    "\N{GREEK CAPITAL LETTER NU}": "N",
    "\N{GREEK CAPITAL LETTER OMICRON}": "O",
    "\N{GREEK CAPITAL LETTER RHO}": "P",
    "\N{GREEK CAPITAL LETTER TAU}": "T",
    "\N{GREEK CAPITAL LETTER UPSILON}": "Y",
    "\N{GREEK CAPITAL LETTER CHI}": "X",
    "\N{ARMENIAN SMALL LETTER OH}": "o",
    "\N{ARMENIAN SMALL LETTER SEH}": "u",
    "\N{LATIN SMALL LETTER DOTLESS I}": "i",
    "\N{LATIN SMALL LETTER ALPHA}": "a",
}
_HOMOGLYPH_RE = re.compile("[" + "".join(_HOMOGLYPHS) + "]")
_WORD_RE = re.compile(r"\w+")
_TABLE: dict | None = None


def _char_table() -> dict:
    global _TABLE
    if _TABLE is None:
        t = {c: None for c in range(sys.maxunicode + 1) if unicodedata.category(chr(c)) == "Cf"}
        t.update({c: None for c in _INVISIBLE_EXTRA})
        t[0x2800] = " "
        for c in [*range(0xFF01, 0xFF5F), *range(0x1D400, 0x1D800)]:
            folded = unicodedata.normalize("NFKC", chr(c))
            if folded != chr(c) and folded.isascii():
                t[c] = folded
        _TABLE = t
    return _TABLE


def _is_latin(ch: str) -> bool:
    return ch.isalpha() and ord(ch) < 0x250


def _mostly_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    other = sum(1 for c in letters if not _is_latin(c) and c not in _HOMOGLYPHS)
    return other < 0.1 * max(1, len(letters))


def _map_homoglyphs(text: str, mostly_latin: bool | None = None) -> str:
    if not _HOMOGLYPH_RE.search(text):
        return text
    latin = _mostly_latin(text) if mostly_latin is None else mostly_latin

    def fix(m: re.Match) -> str:
        w = m.group(0)
        if not _HOMOGLYPH_RE.search(w) or any(
            c.isalpha() and not _is_latin(c) and c not in _HOMOGLYPHS for c in w
        ):
            return w
        if latin or any(_is_latin(c) for c in w):
            return "".join(_HOMOGLYPHS.get(c, c) for c in w)
        return w

    return _WORD_RE.sub(fix, text)


def _remove_ai_header(text: str) -> str:
    paragraphs = [p for p in text.split("\n") if p.strip()]
    if not paragraphs:
        return text
    first = emoji.replace_emoji(re.sub(r"^[^a-zA-Z0-9]*", "", paragraphs[0]), "")
    if first.startswith(_BOILERPLATE_STARTS) and len(paragraphs) > 1:
        text = "\n".join(paragraphs[1:])
    return text


def normalize_text(text: str) -> str:
    text = emoji.demojize(unicodedata.normalize("NFC", text or ""))
    text = _map_homoglyphs(text.translate(_char_table()))
    if "</think>" in text:
        text = text.split("</think>")[1].strip()
    return re.sub(r"\s+", " ", _remove_ai_header(text).lower()).strip()
