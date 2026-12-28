"""Tabularis R1.1: ModernBERT-base trained on RAID and six more sets, P(AI). Run as its card's
inference notes say: NFKC, zero-width characters stripped, whitespace collapsed, the forward pass
under bf16 autocast."""

import re
import unicodedata
from datetime import date

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link

ZERO_WIDTH = re.compile(
    "[\N{ZERO WIDTH SPACE}-\N{RIGHT-TO-LEFT MARK}\N{WORD JOINER}"
    "\N{ZERO WIDTH NO-BREAK SPACE}\N{SOFT HYPHEN}]"
)
SPACES = re.compile(r"\s+")


class Tabularis(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="modernbert-base",
            version=1,
            name="Tabularis R1.1",
            size="149M",
            repo="tabularisai/ai-text-detection",
            revision="4bf4a146a66df346e5b54e4b5ebda3fee1a19a86",
            base="answerdotai/ModernBERT-base",
            released=date(2026, 5, 20),
            # its RAID submission, with the leaderboard's own scores
            links=[Link(kind="report", url="https://github.com/liamdugan/raid/pull/137")],
            license="MIT",
            batch_size=128,
            mixed=False,
            ai_index=1,  # no label map; its card's snippet reads index 1 as AI
            temperature=1.0,
            dtype="float32",
            autocast="bfloat16",
            max_length=512,
            cut=0.5,  # "prediction is binary"
        )

    def clean(self, text: str) -> str:
        text = ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))
        return SPACES.sub(" ", text).strip()
