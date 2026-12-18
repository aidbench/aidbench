"""ParaTrace v10's text preparation, `prepare` of its `detector.py` with the defaults its
`Detector.predict` uses: `normalize(clean_text_keep_lines(text))`.

Copied from empirischtech/paratrace-v10@c91e6536285ca3a7cec4b674425ea5167daed46e, CC BY-NC-SA 4.0
(ParaTrace). Kept: the code on that path, unchanged. Cut: the branches its defaults never take
(`detokenize`'s `legacy_hc3`, `ptb` and `join_hyphens`, `normalize`'s per-stage switches) and the
functions `prepare` does not call. Non-ASCII characters are written as named escapes."""

import re
import unicodedata

# --- normalization: invisible characters, homoglyphs, whitespace -----------------------------

# zero-width and bidi characters, word joiners and invisible operators, BOM, soft hyphen
_INVISIBLE = re.compile(
    "[\N{ZERO WIDTH SPACE}-\N{RIGHT-TO-LEFT MARK}"
    "\N{LEFT-TO-RIGHT EMBEDDING}-\N{RIGHT-TO-LEFT OVERRIDE}"
    "\N{WORD JOINER}-\N{INVISIBLE PLUS}"
    "\N{ZERO WIDTH NO-BREAK SPACE}\N{SOFT HYPHEN}]"
)

# non-ASCII characters that render as ASCII ones, which NFKC does not fold
_CONFUSABLES = {
    "\N{CYRILLIC SMALL LETTER A}": "a",
    "\N{CYRILLIC CAPITAL LETTER A}": "A",
    "\N{CYRILLIC SMALL LETTER IE}": "e",
    "\N{CYRILLIC CAPITAL LETTER IE}": "E",
    "\N{CYRILLIC SMALL LETTER O}": "o",
    "\N{CYRILLIC CAPITAL LETTER O}": "O",
    "\N{CYRILLIC SMALL LETTER ER}": "p",
    "\N{CYRILLIC CAPITAL LETTER ER}": "P",
    "\N{CYRILLIC SMALL LETTER ES}": "c",
    "\N{CYRILLIC CAPITAL LETTER ES}": "C",
    "\N{CYRILLIC SMALL LETTER U}": "y",
    "\N{CYRILLIC CAPITAL LETTER U}": "Y",
    "\N{CYRILLIC SMALL LETTER HA}": "x",
    "\N{CYRILLIC CAPITAL LETTER HA}": "X",
    "\N{CYRILLIC SMALL LETTER BYELORUSSIAN-UKRAINIAN I}": "i",
    "\N{CYRILLIC CAPITAL LETTER BYELORUSSIAN-UKRAINIAN I}": "I",
    "\N{CYRILLIC SMALL LETTER JE}": "j",
    "\N{CYRILLIC CAPITAL LETTER JE}": "J",
    "\N{CYRILLIC SMALL LETTER SHHA}": "h",
    "\N{CYRILLIC CAPITAL LETTER EN}": "H",
    "\N{CYRILLIC SMALL LETTER KA}": "k",
    "\N{CYRILLIC CAPITAL LETTER KA}": "K",
    "\N{CYRILLIC SMALL LETTER EM}": "m",
    "\N{CYRILLIC CAPITAL LETTER EM}": "M",
    "\N{CYRILLIC SMALL LETTER TE}": "t",
    "\N{CYRILLIC CAPITAL LETTER TE}": "T",
    "\N{CYRILLIC CAPITAL LETTER VE}": "B",
    "\N{CYRILLIC SMALL LETTER GHE}": "r",
    "\N{CYRILLIC CAPITAL LETTER DZE}": "S",
    "\N{CYRILLIC SMALL LETTER DZE}": "s",
    "\N{CYRILLIC SMALL LETTER PALOCHKA}": "l",
    "\N{CYRILLIC CAPITAL LETTER ZE}": "3",
    "\N{CYRILLIC CAPITAL LETTER PE}": "n",
    "\N{CYRILLIC CAPITAL LETTER EF}": "O",
    "\N{GREEK SMALL LETTER ALPHA}": "a",
    "\N{GREEK CAPITAL LETTER ALPHA}": "A",
    "\N{GREEK SMALL LETTER EPSILON}": "e",
    "\N{GREEK CAPITAL LETTER EPSILON}": "E",
    "\N{GREEK SMALL LETTER OMICRON}": "o",
    "\N{GREEK CAPITAL LETTER OMICRON}": "O",
    "\N{GREEK SMALL LETTER RHO}": "p",
    "\N{GREEK CAPITAL LETTER RHO}": "P",
    "\N{GREEK SMALL LETTER UPSILON}": "u",
    "\N{GREEK CAPITAL LETTER UPSILON}": "Y",
    "\N{GREEK SMALL LETTER IOTA}": "i",
    "\N{GREEK CAPITAL LETTER IOTA}": "I",
    "\N{GREEK SMALL LETTER KAPPA}": "k",
    "\N{GREEK CAPITAL LETTER KAPPA}": "K",
    "\N{GREEK SMALL LETTER NU}": "v",
    "\N{GREEK CAPITAL LETTER NU}": "N",
    "\N{GREEK SMALL LETTER CHI}": "x",
    "\N{GREEK CAPITAL LETTER CHI}": "X",
    "\N{GREEK SMALL LETTER BETA}": "B",
    "\N{GREEK CAPITAL LETTER BETA}": "B",
    "\N{GREEK CAPITAL LETTER ETA}": "H",
    "\N{GREEK CAPITAL LETTER MU}": "M",
    "\N{GREEK CAPITAL LETTER TAU}": "T",
    "\N{GREEK CAPITAL LETTER ZETA}": "Z",
    "\N{GREEK CAPITAL LETTER LAMDA}": "A",
    "\N{GREEK CAPITAL LETTER OMEGA}": "O",
    "\N{ARMENIAN SMALL LETTER CO}": "g",
    "\N{CHEROKEE LETTER A}": "D",
    "\N{CHEROKEE LETTER TLE}": "L",
    "\N{LEFT SINGLE QUOTATION MARK}": "'",
    "\N{RIGHT SINGLE QUOTATION MARK}": "'",
    "\N{SINGLE LOW-9 QUOTATION MARK}": "'",
    "\N{SINGLE HIGH-REVERSED-9 QUOTATION MARK}": "'",
    "\N{LEFT DOUBLE QUOTATION MARK}": '"',
    "\N{RIGHT DOUBLE QUOTATION MARK}": '"',
    "\N{DOUBLE LOW-9 QUOTATION MARK}": '"',
    "\N{DOUBLE HIGH-REVERSED-9 QUOTATION MARK}": '"',
    "\N{HYPHEN}": "-",
    "\N{NON-BREAKING HYPHEN}": "-",
    "\N{FIGURE DASH}": "-",
    "\N{EN DASH}": "-",
    "\N{EM DASH}": "-",
    "\N{HORIZONTAL BAR}": "-",
    "\N{MINUS SIGN}": "-",
    "\N{HORIZONTAL ELLIPSIS}": "...",
    "\N{NO-BREAK SPACE}": " ",
}
_CONFUSABLE_TABLE = str.maketrans(_CONFUSABLES)

_WHITESPACE_RUN = re.compile(
    "[ \t\N{EN QUAD}-\N{HAIR SPACE}\N{MEDIUM MATHEMATICAL SPACE}\N{IDEOGRAPHIC SPACE}]+"
)
_BLANK_LINES = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")


def normalize(text: str) -> str:
    """Invisibles go before the confusables, so a zero-width character cannot hide a homoglyph;
    whitespace goes last, after NFKC has turned the exotic spaces it knows into plain ones."""
    text = _INVISIBLE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_CONFUSABLE_TABLE)
    text = _WHITESPACE_RUN.sub(" ", text)
    text = _TRAILING_WS.sub("\n", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


# --- undoing word tokenization ("do n't", "word ,") -----------------------------------------

_H = r"[^\S\n]"  # whitespace other than a line break: no rule joins two lines

# not before a closing quote: "the letter 's'" is a quoted letter
_CLITIC = re.compile(rf"{_H}+(n't|'s|'re|'ve|'ll|'d|'m)\b(?!')", re.IGNORECASE)
_PTB_WORD = re.compile(r"\b([Gg]on|[Ww]an|[Gg]ot|[Gg]im|[Ll]em) (na|ta|me)\b")
_PTB_PAIRS = frozenset({("gon", "na"), ("wan", "na"), ("got", "ta"), ("gim", "me"), ("lem", "me")})
# not an emoticon (":)"), not an ellipsis that starts a token ("first ...or"); braces stay.
# \U0000201d and \U00002019 are the curly closing quotes
_SPACE_BEFORE_PUNCT = re.compile(
    rf"{_H}+(?![:;]-?[()]|\.{{2,}}[^\W_])([,.;:?!%)\]])"
    rf"(?=[\s\"'\U0000201d\U00002019,.;:?!%)\]}}]|$)"
)
# the space before the punctuation instead of after it ("query .Pain"): moved, not deleted
_MISPLACED_COMMA = re.compile(rf"(?<=\w){_H}+([,;])(?=[^\W\d_])")
_MISPLACED_STOP = re.compile(rf"(?<=\w){_H}+([.!?])(?=[A-Z](?:[a-z]|{_H}))")
_SPACE_AFTER_OPEN = re.compile(rf"(?<![:;])(?<![:;]-)([(\[]){_H}+")
_QUOTED = re.compile(rf'(?:(?<=[\s(\[{{])|^)"{_H}+([^"\n]*?){_H}+"(?=[\s,.;:?!)\]}}]|$)')
_LONE_OPENER = re.compile(rf'(?:(?<=[,:]{_H})|^)"{_H}+(?=[A-Z0-9])(?!I\b)')
_LONE_CLOSER = re.compile(rf'([.!?]){_H}+"(?={_H}+[a-z])')
_SPACES = re.compile(r"[ \t]{2,}")
_HSPACE = " \t\f\v\r"

# typographic variants that depend on the editor or scraper, not on the writer
_WIDE_SPACE = re.compile(
    "[\N{NO-BREAK SPACE}\N{OGHAM SPACE MARK}\N{EN QUAD}-\N{HAIR SPACE}"
    "\N{NARROW NO-BREAK SPACE}\N{MEDIUM MATHEMATICAL SPACE}\N{IDEOGRAPHIC SPACE}]"
)
_ZERO_WIDTH = re.compile(
    "[\N{ZERO WIDTH SPACE}-\N{ZERO WIDTH JOINER}\N{WORD JOINER}\N{ZERO WIDTH NO-BREAK SPACE}]"
)
_TYPOGRAPHY = str.maketrans(
    "\N{LEFT SINGLE QUOTATION MARK}\N{RIGHT SINGLE QUOTATION MARK}"
    "\N{SINGLE LOW-9 QUOTATION MARK}\N{SINGLE HIGH-REVERSED-9 QUOTATION MARK}"
    "\N{LEFT DOUBLE QUOTATION MARK}\N{RIGHT DOUBLE QUOTATION MARK}"
    "\N{DOUBLE LOW-9 QUOTATION MARK}\N{DOUBLE HIGH-REVERSED-9 QUOTATION MARK}",
    "''''\"\"\"\"",
)


def normalize_typography(text: str) -> str:
    """No-break and thin spaces to a space, zero-width characters dropped, quotes straightened.
    Line breaks are kept."""
    text = _WIDE_SPACE.sub(" ", text or "")
    return _ZERO_WIDTH.sub("", text).translate(_TYPOGRAPHY)


def _rejoin_ptb_word(match: re.Match) -> str:
    head, tail = match.group(1), match.group(2)
    return head + tail if (head.lower(), tail) in _PTB_PAIRS else match.group(0)


def _attach_lone_quotes(text: str) -> str:
    """Attach a space-padded double quote to the word its position implies. With an even
    number of quotes the 1st, 3rd, ... open and the others close; with an odd count only a
    quote padded on both sides with local evidence moves ('says, " My' -> 'says, "My',
    'No! " he' -> 'No!" he')."""
    parts = text.split('"')
    if len(parts) % 2 == 0:
        return _LONE_OPENER.sub('"', _LONE_CLOSER.sub(r'\1"', text))
    for k in range(len(parts) - 1):
        before, after = parts[k], parts[k + 1]
        # never strip the only thing between two quotes: '. " "Use' is two quotes
        if k % 2 == 0:  # opening quote
            opens = not before or before[-1].isspace() or before[-1] in "(["
            if opens and after[:1] in (" ", "\t") and after.strip():
                parts[k + 1] = after.lstrip(_HSPACE)
        elif before[-1:] in (" ", "\t") and before.strip():
            if not after or after[0].isspace() or after[0] in ",.;:?!)]":
                parts[k] = before.rstrip(_HSPACE)
    return '"'.join(parts)


def detokenize(text: str) -> str:
    """Undo Penn-Treebank-style word tokenization; a no-op on ordinary prose."""
    text = text or ""
    text = _CLITIC.sub(r"\1", text)
    text = _PTB_WORD.sub(_rejoin_ptb_word, text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _MISPLACED_COMMA.sub(r"\1 ", text)
    text = _MISPLACED_STOP.sub(r"\1 ", text)
    text = _SPACE_AFTER_OPEN.sub(r"\1", text)
    text = _QUOTED.sub(r'"\1"', text)
    text = _attach_lone_quotes(text)
    return _SPACES.sub(" ", text).strip()


# --- dash folding, a cut-off last sentence ----------------------------------------------------

_PUNCTUATION = str.maketrans(
    {
        "\N{HYPHEN}": "-",
        "\N{NON-BREAKING HYPHEN}": "-",
        "\N{FIGURE DASH}": "-",
        "\N{EN DASH}": "-",
        "\N{MINUS SIGN}": "-",
        "\N{EM DASH}": " - ",
        "\N{HORIZONTAL BAR}": " - ",
        "\N{HORIZONTAL ELLIPSIS}": "...",
    }
)
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*(?=\s|$)")
_TERMINATED = re.compile(r"(?:[.!?][\"')\]]*|[:;]-?[()DPp])$")
_ABBREVIATION_END = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|vs|al|Fig|No|Vol|e\.g|i\.e|U\.S|a\.m|p\.m)"
    r"|(?<![\w.])[A-HJ-Z])\.$"
)


def fold_punctuation(text: str) -> str:
    return text.translate(_PUNCTUATION)


def trim_unterminated_tail(text: str) -> str:
    """Cut a text that stops mid-sentence back to its last sentence end. Left alone: a text
    that ends terminated or with an emoticon, has no sentence end, or whose unterminated tail is
    more than half its words. A period after an abbreviation or an initial ends no sentence."""
    if not text or _TERMINATED.search(text, max(0, len(text) - 8)):
        return text
    cut = None
    for match in _SENTENCE_END.finditer(text):
        stop = match.group(0)
        if (
            stop[0] == "."
            and stop.rstrip("\"')]") == "."
            and _ABBREVIATION_END.search(text, max(0, match.start() - 8), match.start() + 1)
        ):
            continue
        cut = match.end()
    if cut is None or 2 * len(text[:cut].split()) < len(text.split()):
        return text
    return text[:cut]


# --- the training data's cleaning, lines kept --------------------------------------------------

_PTB_OPEN = re.compile(r"``[^\S\n]*")
_PTB_CLOSE = re.compile(r"[^\S\n]*''")
_GUILLEMET = re.compile("[^\\S\\n]*\N{RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK}")
_SPLIT_APOSTROPHE = re.compile(r"(?<=\w) ' (?=(?:t|s|re|ve|ll|d|m)\b)")
_MD_HEADING = re.compile(r"(?m)^[^\S\n]{0,3}#{1,6}[^\S\n]+")
_MD_BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", re.DOTALL)
_MD_ITALIC = re.compile(r"(?<![*\w])\*(?=\S)([^*\n]+?)[^\S\n]*\*(?![*\w])")
_LIST_MARKER = re.compile("(?m)^([^\\S\\n]*)[*+\N{BULLET}][^\\S\\n]+")


def clean_text_keep_lines(text: str) -> str:
    """Line breaks kept, list markers unified to "- "."""
    text = fold_punctuation(normalize_typography(text or ""))
    text = _PTB_OPEN.sub('"', text)
    text = _PTB_CLOSE.sub('"', text)
    text = _GUILLEMET.sub("", text)
    text = _SPLIT_APOSTROPHE.sub("'", text)
    text = _MD_HEADING.sub("", text)
    text = _LIST_MARKER.sub(r"\1- ", text)
    text = _MD_BOLD.sub(r"\2", text)
    text = _MD_ITALIC.sub(r"\1", text)
    text = "\n".join(detokenize(line) for line in text.split("\n"))
    return trim_unterminated_tail(text.strip())


def prepare(text: str) -> str:
    return normalize(clean_text_keep_lines(text))
