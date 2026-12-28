"""ProseLens (IdeaLens authors, arXiv 2610.06778): ModernBERT-large, P(AI)."""

from datetime import date

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link


class ProseLens(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="modernbert-l",
            version=1,
            name="ProseLens",
            size="395M",
            repo="rishanthrajendhran/ProseLens-ModernBERT-L",
            revision="0e5cb1fb2a88026445a70e984e073fe4285e7998",
            base="answerdotai/ModernBERT-large",
            released=date(2026, 8, 31),
            links=[
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2610.06778",
                    title="Rajendhran et al., ICLR 2027",
                ),
                Link(kind="code", url="https://github.com/RishanthRajendhran/IdeaLens"),
            ],
            license="MIT",
            batch_size=8,  # 8 x 8,192 tokens fits
            mixed=False,
            ai_index=1,
            temperature=1.0,
            dtype="float32",
            autocast=None,
            max_length=8192,
            cut=0.81209603279829023,  # its thresholds.json: AI when P(human) < 0.18790396720170977
        )
