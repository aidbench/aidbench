"""TMR: RoBERTa-base trained on RAID, P(AI)."""

from datetime import date

from aidbench.classifier import Classifier, ClassifierDesc


class Tmr(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="roberta-base",
            version=1,
            name="TMR",
            size="125M",
            repo="Oxidane/tmr-ai-text-detector",
            revision="0ceddea903015ef99cbaa040a4d8a216aed9c683",
            base="FacebookAI/roberta-base",
            released=date(2026, 2, 23),
            license="MIT",
            batch_size=128,
            mixed=False,
            ai_index=1,
            temperature=1.0,
            dtype="float32",
            autocast=None,
            max_length=512,
            cut=0.5,  # its card: is_ai = ai_probability > 0.5
        )
