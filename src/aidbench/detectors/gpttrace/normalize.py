"""GPTTrace's text preparation, `normalize_text` of its `normalize.py`: invisible characters
dropped, Cyrillic and Greek look-alike letters folded to Latin in mostly-Latin text.

Copied from github.com/andrewnakas/gpttrace@150025fdd103c9bd080014201f7c6c91e26ea2bf
`eval/train/text/normalize.py`, MIT; the same file as the `normalize.py` of the v8s model repo.
Kept: the code, unchanged, without its typography folding: it is off unless `GT_NORM_TYPO=1`,
and a repo whose model was trained with it ships a copy that turns it on; v8s's does not.
Non-ASCII characters are written as escapes."""

import re
import unicodedata

HOMOGLYPHS = {
    "\N{CYRILLIC SMALL LETTER A}": "a",
    "\N{CYRILLIC SMALL LETTER IE}": "e",
    "\N{CYRILLIC SMALL LETTER O}": "o",
    "\N{CYRILLIC SMALL LETTER ER}": "p",
    "\N{CYRILLIC SMALL LETTER ES}": "c",
    "\N{CYRILLIC SMALL LETTER U}": "y",
    "\N{CYRILLIC SMALL LETTER HA}": "x",
    "\N{CYRILLIC SMALL LETTER BYELORUSSIAN-UKRAINIAN I}": "i",
    "\N{CYRILLIC SMALL LETTER JE}": "j",
    "\N{CYRILLIC SMALL LETTER DZE}": "s",
    "\N{CYRILLIC SMALL LETTER SHHA}": "h",
    "\N{CYRILLIC SMALL LETTER KOMI DE}": "d",
    "\N{CYRILLIC SMALL LETTER QA}": "q",
    "\N{CYRILLIC SMALL LETTER WE}": "w",
    "\N{CYRILLIC SMALL LETTER PALOCHKA}": "l",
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
    "\N{CYRILLIC CAPITAL LETTER BYELORUSSIAN-UKRAINIAN I}": "I",
    "\N{CYRILLIC CAPITAL LETTER JE}": "J",
    "\N{CYRILLIC CAPITAL LETTER DZE}": "S",
    "\N{CYRILLIC CAPITAL LETTER STRAIGHT U}": "Y",
    "\N{CYRILLIC CAPITAL LETTER KOMI DE}": "D",
    "\N{CYRILLIC CAPITAL LETTER QA}": "Q",
    "\N{CYRILLIC CAPITAL LETTER WE}": "W",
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
    "\N{GREEK SMALL LETTER OMICRON}": "o",
    "\N{GREEK SMALL LETTER NU}": "v",
    "\N{GREEK SMALL LETTER IOTA}": "i",
    "\N{GREEK SMALL LETTER KAPPA}": "k",
    "\N{GREEK SMALL LETTER RHO}": "p",
    "\N{GREEK SMALL LETTER TAU}": "t",
    "\N{GREEK SMALL LETTER UPSILON}": "u",
    "\N{GREEK SMALL LETTER CHI}": "x",
    "\N{GREEK SMALL LETTER ALPHA}": "a",
}
LOOKALIKE = re.compile("[" + "".join(HOMOGLYPHS) + "]")
GREEK_CYRILLIC = re.compile("[Ͱ-ϿЀ-ԯ]")  # Greek and Coptic, Cyrillic
LATIN = re.compile("[A-Za-z]")
LETTERS = re.compile(r"[^\W\d_]+")


def _invisible(c: str) -> bool:
    return (
        unicodedata.category(c) == "Cf"
        or "\N{VARIATION SELECTOR-1}" <= c <= "\N{VARIATION SELECTOR-16}"
    )


def _map(w: str) -> str:
    return LOOKALIKE.sub(lambda m: HOMOGLYPHS[m.group(0)], w)


def normalize_text(text: str) -> str:
    t = "".join(c for c in str(text) if not _invisible(c))
    look = LOOKALIKE.findall(t)
    if not look:
        return t
    foreign = len(GREEK_CYRILLIC.findall(t)) - len(look)
    if len(LATIN.findall(t)) <= foreign:
        return t
    return LETTERS.sub(
        lambda m: m.group(0) if GREEK_CYRILLIC.search(_map(m.group(0))) else _map(m.group(0)),
        t,
    )
