"""The text cleanup the voi-slop-detect releases were trained behind: `ascii_typography`, then
`blank_code_blocks`, as slopdetect's `Scorer.score` did at their date (git 0e6304a, 2026-11-16)
and as `modelInput` of voightkampfflabs/slop-detect-extension does.

Copied from slopdetect's `markdown.py` at that commit, Apache-2.0. Kept: these two functions and
what they use, unchanged but for `ascii_typography`'s docstring, which names the characters in
words. Non-ASCII characters are written as named escapes."""

import re
from collections.abc import Callable

URL_CHARS = r"[^\s<>\[\]`]"
HREF = r"(?:[^()\s]|\([^()\s]*\))*"  # balanced parens allowed, as in wiki URLs
SPAN_RE = re.compile(
    r"(?P<code>^(?P<fence>`{3,}|~{3,}).*?(?:^(?P=fence)[ \t]*$|\Z)|``[^\n]*?``|`[^`\n]*`)"
    r"|(?P<math>\$\$.*?\$\$|\$ ?(?!\s)[^$\n]*?(?<!\s) ?\$(?!\d)|\\[A-Za-z]+)"
    r"|<(?P<auto>https?://[^\s<>]+)>"
    rf"|\[(?P<text>[^\]\n]*)\]\((?P<href>https?://{HREF})\)"
    rf"|(?P<bare>https?://{URL_CHARS}+)",
    re.MULTILINE | re.DOTALL,
)
TYPOGRAPHY = (
    (
        re.compile(
            "[\N{LEFT SINGLE QUOTATION MARK}\N{RIGHT SINGLE QUOTATION MARK}"
            "\N{SINGLE LOW-9 QUOTATION MARK}]"
        ),
        "'",
    ),
    (
        re.compile(
            "[\N{LEFT DOUBLE QUOTATION MARK}\N{RIGHT DOUBLE QUOTATION MARK}"
            "\N{DOUBLE LOW-9 QUOTATION MARK}]"
        ),
        '"',
    ),
    (re.compile("\N{HORIZONTAL ELLIPSIS}"), "..."),
    (re.compile("[ \t]*\N{EM DASH}[ \t]*| \N{EN DASH} "), " - "),
)


def ascii_typography(text: str) -> str:
    """`text` with curly quotes, the ellipsis and the em dash in their ASCII forms outside code,
    math and link spans. Every training text went through it (inside `format_markdown`), so text
    scored at inference must too: the classifier has seen next to no curly quote or em dash in
    any class."""
    return _outside_spans(text, _typography)


def blank_code_blocks(text: str) -> str:
    """`text` with each fenced code block emptied to a bare fence pair: the classifier input.
    Edits copy code verbatim, so it carries no label signal, and a long block would eat the
    token window the prose needs. Inline code stays: it is part of the sentence."""
    return SPAN_RE.sub(lambda m: "```\n```" if m.group("fence") else m.group(0), text)


def _outside_spans(text: str, fn: Callable[[str], str]) -> str:
    """Apply `fn` to the text between code, math and link spans; leave the spans alone."""
    out, pos = [], 0
    for m in SPAN_RE.finditer(text):
        out.append(fn(text[pos : m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(fn(text[pos:]))
    return "".join(out)


def _typography(text: str) -> str:
    for pattern, replacement in TYPOGRAPHY:
        text = pattern.sub(replacement, text)
    return text
