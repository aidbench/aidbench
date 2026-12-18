"""Vanguard (Team DACTYL, PAN-CLEF 2026 2nd place, arXiv 2607.17382): ModernBERT-large with one
logit, P(AI) its sigmoid."""

from aidbench.classifier import Classifier, ClassifierMeta


class Vanguard(Classifier):
    def meta(self) -> ClassifierMeta:
        return ClassifierMeta(
            variant="modernbert-large",
            version=1,
            repo="ShantanuT01/vanguard-ai-text-detector",
            revision="823061be63b90f2b42f64ac1e1f82772e872533b",
            reference="https://huggingface.co/ShantanuT01/vanguard-ai-text-detector",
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
