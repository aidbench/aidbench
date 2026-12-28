"""Vanguard (Team DACTYL, PAN-CLEF 2026 2nd place, arXiv 2607.17382): ModernBERT-large with one
logit, P(AI) its sigmoid."""

from datetime import date

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link


class Vanguard(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="modernbert-large",
            version=1,
            name="Vanguard",
            size="395M",
            repo="ShantanuT01/vanguard-ai-text-detector",
            revision="823061be63b90f2b42f64ac1e1f82772e872533b",
            base="answerdotai/ModernBERT-large",
            released=date(2026, 7, 18),
            links=[
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2607.17382",
                    title="Thorat, CLEF 2026 Working Notes",
                )
            ],
            license="MIT",
            batch_size=64,
            mixed=False,
            ai_index=0,  # its one logit
            temperature=1.0,
            dtype="float32",
            autocast=None,
            max_length=512,  # max_len of the authors' LibAUCTrainer, which their configs don't set
            cut=0.5,  # its card: AI when P(AI) > 0.5
        )
