"""A port of slop-score's per-text Slop Score at 289264a, (C) 2025 Sam Paech, MIT (see LICENSE)."""

import bisect
import gzip
import json
import re
from importlib.resources import files

SPACE = "[\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]"  # JS \s
DOT = "[^\n\r\u2028\u2029]"  # JS .
QUOTE = "[\"']"  # JS [""']
NOT_QUOTE = "[^\"']"  # JS [^""']
MAXG = 160
PRON = r"(?:it|they|this|that)"
BE = r"(?:is|are|was|were)"
BE_NEG = r"(?:is\s+not|are\s+not|was\s+not|were\s+not|isn't|aren't|wasn't|weren't|ain't)"
REPORTER = r"(?:knew|know|thought|think|said|says|told|heard|learned)"
START = r"(?:^|(?<=[.?!]\s))"  # JS (?:(?<=^)|(?<=[.?!]\s))
STAGE1 = {  # js/regexes-stage1.js, in its order
    "RE_NOT_BUT": rf"\b(?:(?:{BE_NEG})|not(?!\s+(?:that|only)\b))\s+"
    rf"(?:(?!\bbut\b|[.?!]){DOT}){{1,100}}?"
    r"[,;:]\s*but\s+"
    r"(?!when\b|while\b|which\b|who\b|whom\b|whose\b|where\b|if\b|that\b|as\b|because\b|"
    r"although\b|though\b|till\b|until\b|unless\b|"
    r"here\b|there\b|then\b|my\b|we\b|I\b|you\b|it\s+seems\b|it\s+appears\b|it\s+felt\b|"
    r"it\s+looks?\b|anything\b)",
    "RE_NOT_DASH": r"\b(?:\w+n't|not)\s+(?:just|only|merely)?\s+"
    rf"(?:(?![.?!]){DOT}){{1,{MAXG}}}?"
    r"(?:-|\s-\s|[\u2014\u2013])\s*"
    rf"{PRON}\s+(?:(?:'re|are|'s|is|were|was)\b|(?!'re|are|'s|is|were|was)[*_~]*[a-z]\w*)",
    "RE_PRON_BE_NOT_SEP_BE": rf"{START}\s*{QUOTE}?"
    rf"(?:(?:{PRON}\s+{BE}\s+not)|(?:{PRON}\s+{BE}n't)|(?:it's|they're|that's)\s+not)\b"
    rf"[^.?!]{{0,{MAXG}}}[.;:?!]\s*{QUOTE}?"
    rf"{PRON}\s+(?:{BE}|(?:'s|'re))\b(?!\s+not\b)",
    "RE_NP_BE_NOT_SEP_THEY_BE": rf"{START}\s*"
    rf"(?![^.?!]{{0,80}}\b{REPORTER}\b[^.?!]{{0,40}}?\bthat\b)"
    r"(?!\s*not\s+without\b)"
    r"(?![^.?!]{0,50}\bnot\s+put\b)"
    rf"[^.?!]{{0,{MAXG}}}?\b(?:{BE_NEG})\b[^.?!]{{0,{MAXG}}}[.;:?!]\s*"
    rf"{QUOTE}?{PRON}\b(?:'re|\s+(?:are|were|is|was))\b(?!\s+not\b)",
    "RE_NO_LONGER": rf"{START}\s*[^.?!]{{0,{MAXG}}}\bno\s+longer\b[^.;:?!]{{0,{MAXG}}}"
    r"[.;:?!]\s*(?:it|they|this|that)\s+(?:is|are|was|were)\b(?!\s+not\b)",
    "RE_NOT_JUST_SEP": rf"{START}\s*{QUOTE}?"
    rf"{PRON}\b(?:'s|'re|\s+(?:is|are|was|were))?\s+not\s+just\b[^.?!]{{0,{MAXG}}}[.?!]\s*"
    rf"{QUOTE}?{PRON}\b(?:'s|'re|\s+(?:is|are|was|were))\b(?!\s+not\b)",
    "RE_NOT_PERIOD_SAMEVERB": rf"{START}[^.?!]*?\b(?:do|does|did)n't\b\s+"
    r"(?:(?:\w+\s+){0,2})([a-z]{3,})\b[^.?!]*[.?!]\s*"
    rf"{PRON}\s+\1(?:ed|es|s|ing)?\b",
    "RE_SIMPLE_BE_NOT_IT_BE": rf"{START}\s*{QUOTE}?"
    r"(?!he\b|she\b|i\b|you\b|we\b)"
    rf"(?![^.?!]{{0,80}}\b{REPORTER}\b[^.?!]{{0,40}}?\bthat\b)"
    rf"[^.?!]{{0,{MAXG}}}?\b{BE_NEG}\b[^.?!]{{0,{MAXG}}}[.;:?!]\s*"
    rf"{QUOTE}?it(?:'s|\s+(?:is|are|was|were))\b",
    "RE_EMBEDDED_NOT_JUST_SEP": rf"{START}"
    r"[^.?!]{0,80}?\b(?:(?:it|they)\s+(?:is|are)|(?:it's|they're))\s+not\s+just\b"
    rf"[^.?!]{{0,{MAXG}}}[.?!]\s*"
    r"(?:(?:it|they)\s+(?:is|are)|(?:it's|they're))\b",
    "RE_DIALOGUE_NOT_JUST": rf"{QUOTE}?{PRON}(?:'re|'s|\s+(?:are|is|was|were))\s+not\s+just\b"
    rf"{NOT_QUOTE}{{0,{MAXG}}}{QUOTE}?\s*"
    r"(?:[^.?!]{0,80}\b(?:said|asked|whispered|muttered|replied|added|shouted|cried)\b"
    r"[^.?!]{0,80}[.?!]\s*)?"
    rf"{QUOTE}?{PRON}(?:'re|'s|\s+(?:are|is|was|were))\s+[*_~]?[a-z]\w*",
}
# JS regexes without the u flag: ASCII \w and \b, case folding of ASCII only
PATTERNS = [re.compile(p.replace(r"\s", SPACE), re.IGNORECASE | re.ASCII) for p in STAGE1.values()]
SENTENCE = re.compile(r"[^.!?]*[.!?]")
NORMALIZE = str.maketrans(
    {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "\u2014": "-", "\u2013": "-"}
)
QUOTES = str.maketrans(
    {c: "'" for c in "\u2018\u2019\u201a\u201b\u2032\u02bc\uff07`"}
    | {c: '"' for c in "\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb\uff02"}
)
WORD = re.compile(r"[a-z']+")
ALPHA = re.compile(r"[a-z]+(?:'[a-z]+)?")
PHRASE = re.compile(r"[a-z]+(?:'[a-z]+)?(?:\s+[a-z]+(?:'[a-z]+)?)*")


class Contrast:
    """Stage 1 of the "not X, but Y" detector: surface patterns, merged over sentence spans."""

    @staticmethod
    def count(text: str) -> int:
        norm = text.translate(NORMALIZE)
        spans = Contrast.spans(norm)
        starts, ends = [s for s, _ in spans], [e for _, e in spans]
        covered = []
        for pattern in PATTERNS:
            for match in pattern.finditer(norm):
                lo = bisect.bisect_right(ends, match.start())
                hi = bisect.bisect_left(starts, match.end()) - 1
                if match.start() < match.end() and lo < len(spans) and lo <= hi:
                    covered.append((lo, hi))
        merged, last = 0, -1
        for lo, hi in sorted(covered):
            if merged and lo <= last:
                last = max(last, hi)
            else:
                merged, last = merged + 1, hi
        return merged

    @staticmethod
    def spans(text: str) -> list[tuple[int, int]]:
        """Sentences as `[^.!?]*[.!?]`, plus the tail after the last one."""
        spans = [(m.start(), m.end()) for m in SENTENCE.finditer(text)]
        end = spans[-1][1] if spans else 0
        return [*spans, (end, len(text))] if end < len(text) else spans


class Scorer:
    def __init__(self, weights: dict[str, float], ranges: dict[str, tuple[float, float]]) -> None:
        self.words = Scorer.phrases("slop_list.json.gz")
        self.trigrams = Scorer.phrases("slop_list_trigrams.json.gz")
        self.weights = weights
        self.ranges = ranges

    def score(self, text: str) -> float:
        """Each rate scaled to the leaderboard's range and clipped, then weighted, times 100."""
        tokens = Scorer.tokens(text)
        n = len(tokens)
        trigrams = (" ".join(tokens[i : i + 3]) for i in range(n - 2))
        chars = len(text.encode("utf-16-le")) // 2  # JS length
        rates = {
            "words": sum(t in self.words for t in tokens) / n * 1000 if n else 0.0,
            "contrast": Contrast.count(text) * 1000.0 / chars if chars else 0.0,
            "trigrams": sum(t in self.trigrams for t in trigrams) / n * 1000 if n else 0.0,
        }
        return (
            sum(self.scaled(part, rate) * self.weights[part] for part, rate in rates.items()) * 100
        )

    def scaled(self, part: str, rate: float) -> float:
        lo, hi = self.ranges[part]
        return max(0.0, min(1.0, (rate - lo) / (hi - lo)))

    @staticmethod
    def tokens(text: str) -> list[str]:
        """`alphaTokens(wordsOnlyLower(text))`."""
        words = (w.strip("'") for w in WORD.findall(text.lower().translate(QUOTES)))
        return [w for w in words if w and ALPHA.fullmatch(w)]

    @staticmethod
    def phrases(name: str) -> set[str]:
        """A slop list as `loadSlopSets` reads it: the first phrase of each entry, lowercased."""
        entries = json.loads(gzip.decompress(files(__package__).joinpath(name).read_bytes()))
        found = (PHRASE.search(str(entry[0]).lower()) for entry in entries if entry)
        return {match.group() for match in found if match}
