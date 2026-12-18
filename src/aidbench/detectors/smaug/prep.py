"""Smaug's text clean-up and decoding, from its `scoring.py`: `norm_text`, then per token six log
features through a fitted linear map, a sentence vote and the character share of each class.

Copied from abacusai/Smaug-AI-Text-Detector-E4B@b8060e1fef0bf5241991cd0a4dccdfd3a4820dd9,
Apache 2.0. Kept: the code of these functions, unchanged but for `token_bounds`, which keeps only
its branch for stored token offsets. Left out: the CRF (see `smaug.py`), marginals and segments.
Non-ASCII characters are written as code points and named escapes."""

import re
import unicodedata

import numpy as np

LOG_CLIP = 1e-4  # probabilities are clipped to [LOG_CLIP, 1] before the log

BYLINE = re.compile(
    r"^(By \. [^.]{3,60} \. )?((PUBLISHED|UPDATED|Last updated at)[^.]{0,80}\. (\| )?)*"
)
# zero-width characters and the soft hyphen
ZW = dict.fromkeys((0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF, 0x00AD))
# Cyrillic and Greek letters that look like Latin ones
CONF = dict(
    zip(
        (
            *(0x0410, 0x0412, 0x0415, 0x041A, 0x041C, 0x041D, 0x041E, 0x0420, 0x0421, 0x0422),
            *(0x0425, 0x0430, 0x0435, 0x043E, 0x0440, 0x0441, 0x0443, 0x0445, 0x0456, 0x0458),
            *(0x0455, 0x0501, 0x051B, 0x051D, 0x0391, 0x0392, 0x0395, 0x0396, 0x0397, 0x0399),
            *(0x039A, 0x039C, 0x039D, 0x039F, 0x03A1, 0x03A4, 0x03A5, 0x03A7, 0x03BF),
        ),
        map(ord, "ABEKMHOPCTXaeopcyxijsdqwABEZHIKMNOPTYXo"),
        strict=True,
    )
)
SENT_END_RE = re.compile(
    "[.!?]+[\"')\\]\N{RIGHT DOUBLE QUOTATION MARK}\N{RIGHT SINGLE QUOTATION MARK}]*(?=\\s|$)"
    "|\\n[ \\t]*\\n"
)


def clean_chars(t: str) -> str:
    t = unicodedata.normalize("NFKC", t.translate(ZW))
    lat = sum("a" <= c.lower() <= "z" for c in t)
    oth = sum(c.isalpha() for c in t) - lat
    return t.translate(CONF) if lat > 2 * oth else t


def norm_text(t: str) -> str:
    """The text as the model reads it: plain quotes and dashes, single spaces, no byline."""
    t = clean_chars(t)
    for x, y in (
        ("\N{RIGHT SINGLE QUOTATION MARK}", "'"),
        ("\N{LEFT SINGLE QUOTATION MARK}", "'"),
        ("\N{LEFT DOUBLE QUOTATION MARK}", '"'),
        ("\N{RIGHT DOUBLE QUOTATION MARK}", '"'),
        ("\N{EM DASH}", " - "),
        ("\N{EN DASH}", "-"),
        ("\N{HORIZONTAL ELLIPSIS}", "..."),
    ):
        t = t.replace(x, y)
    return BYLINE.sub("", " ".join(t.split()))


def token_bounds(n: int, text: str, offsets: list[tuple[int, int]]) -> np.ndarray:
    """Character boundaries of n tokens: n + 1 increasing positions, the token starts."""
    b = np.empty(n + 1)
    b[:n] = [o[0] for o in offsets]
    b[0] = 0
    b[n] = max(len(text), offsets[-1][1])
    return np.maximum.accumulate(b)


def sentence_ids(text: str, bounds: np.ndarray) -> np.ndarray:
    """Sentence index of every token, by the character midpoint of the token."""
    ends = [m.end() for m in SENT_END_RE.finditer(text)]
    mid = (bounds[:-1] + bounds[1:]) / 2
    return np.searchsorted(np.array(ends, dtype=float), mid, side="right")


def features(probs: np.ndarray, segp: np.ndarray) -> np.ndarray:
    p = np.clip(probs.astype(np.float64), LOG_CLIP, 1.0)
    s = np.clip(segp.astype(np.float64), LOG_CLIP, 1.0)
    return np.concatenate([np.log(p), np.log(s)], 1)


def unaries(x: np.ndarray, params: dict) -> np.ndarray:
    """u_i(c) = alpha_c + w_c . x_i + delta_c"""
    d = np.asarray(params["delta"], dtype=np.float64)
    w = np.asarray(params["w"], dtype=np.float64)
    return x @ w.T + np.asarray(params["alpha"], dtype=np.float64) + d


def sentence_vote(labels: np.ndarray, sent: np.ndarray) -> np.ndarray:
    """Every token takes the majority label of its sentence; a tie goes to the lowest class."""
    n_sent = int(sent[-1]) + 1
    cnt = np.zeros((n_sent, 3), dtype=np.int64)
    np.add.at(cnt, (sent, labels), 1)
    return cnt.argmax(1).astype(np.int8)[sent]


def fractions(labels: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    w = np.diff(bounds)
    tot = max(w.sum(), 1e-9)
    return np.array([w[labels == c].sum() / tot for c in range(3)])
