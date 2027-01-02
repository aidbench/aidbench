"""Copied unchanged from `standalone/predict.py` of benjamin-recht/wizard-boxer@5558cb86, MIT."""

import re
import unicodedata

_ELI5_LINK_RE = re.compile(r"\[([^\]]+)\]\(_URL_\d+_\)")
_ELI5_BARE_URL_RE = re.compile(r"_URL_\d+_")
_DIGITS_RE = re.compile(r"\d+(?:[.,]\d+)*")
_PDF_RUNON_RE = re.compile(r"([a-z])\.([A-Z][a-z])")
_PDF_HYPHEN_NL_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_PDF_FOOTNOTE_RE = re.compile(r"(?<=[A-Za-z\)\"'])([.?!,;])(\d{1,3})(?=\s+[A-Z]|\s|$)")


def normalize_text(text: str, mask_digits: bool = False, collapse_whitespace: bool = False) -> str:
    """Apply neutral formatting cleanup matching training-time preprocessing."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if collapse_whitespace:
        text = _PDF_HYPHEN_NL_RE.sub(r"\1\2", text)
        text = _PDF_FOOTNOTE_RE.sub(r"\1", text)
    text = _ELI5_LINK_RE.sub(r"\1", text)
    text = _ELI5_BARE_URL_RE.sub("", text)
    text = _PDF_RUNON_RE.sub(r"\1. \2", text)
    text = text.replace("``", '"').replace("''", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    if mask_digits:
        text = _DIGITS_RE.sub("0", text)
    if collapse_whitespace:
        return re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def make_windows(
    text: str,
    window_words: int = 300,
    stride_words: int = 250,
    min_tail_words: int = 80,
) -> list[tuple[int, int, str]]:
    """Split long texts into overlapping word windows so multi-page docs are not truncated."""
    words = text.split()
    n = len(words)
    if n <= window_words + min_tail_words:
        return [(0, n, text)]
    windows: list[tuple[int, int, str]] = []
    start = 0
    while start < n:
        end = min(n, start + window_words)
        if windows and (end - start) < min_tail_words:
            s = windows[-1][0]  # stretch the last window over the short tail instead of dropping it
            windows[-1] = (s, n, " ".join(words[s:n]))
            break
        if end == n and (end - start) < window_words:
            start = max(0, n - window_words)  # right-align final window so it has full context
        windows.append((start, end, " ".join(words[start:end])))
        if end == n:
            break
        start += stride_words
    return windows
