"""GPTTrace v8s (nakas): an Ettin-1B sequence classifier with two logits `[human, ai]`, as the
usage snippet of its card runs it: `normalize_text`, the first 512 tokens, fp32. `score` is the
logit margin `ai - human`, the scalar the card's threshold is on.

Its author retired it on 2026-12-24 and gated the repo: loading the weights needs access granted
there."""

from datetime import date

import numpy as np

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link
from aidbench.detectors.gpttrace.normalize import normalize_text


class Gpttrace(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="v8s-1b",
            version=1,
            name="GPTTrace v8s",
            size="1B",
            repo="nakas/gpttrace-v8s-1b",
            revision="ac748e32ca8c90bb8858fadc427757728e27b063",
            subfolder="model",  # the full-precision weights and tokenizer of the repo
            base="jhu-clsp/ettin-encoder-1b",
            released=date(2026, 11, 1),
            links=[
                Link(kind="report", url="https://gpttrace.com/ai-detector-benchmark/"),
                Link(kind="code", url="https://github.com/andrewnakas/gpttrace"),
            ],
            license="CC-BY-SA-4.0",
            batch_size=64,
            mixed=False,
            ai_index=1,
            temperature=1.0,
            dtype="float32",
            autocast=None,
            max_length=512,  # its card's usage snippet
            cut=9.3,  # the card's calibrated margin: 1% of its pooled human texts
        )

    def clean(self, text: str) -> str:
        return normalize_text(text)

    def score(self, logits: np.ndarray) -> np.ndarray:
        return logits[:, 1] - logits[:, 0]
