"""TMR: RoBERTa-base trained on RAID, P(AI)."""

from aidbench.classifier import Classifier, ClassifierMeta


class Tmr(Classifier):
    def meta(self) -> ClassifierMeta:
        return ClassifierMeta(
            variant="roberta-base",
            version=1,
            repo="Oxidane/tmr-ai-text-detector",
            revision="0ceddea903015ef99cbaa040a4d8a216aed9c683",
            reference="https://huggingface.co/Oxidane/tmr-ai-text-detector",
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
