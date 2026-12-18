"""RADAR (Hu et al., NeurIPS 2023): RoBERTa-large trained against a Vicuna-7B paraphraser, P(AI)."""

from aidbench.classifier import Classifier, ClassifierMeta


class Radar(Classifier):
    def meta(self) -> ClassifierMeta:
        return ClassifierMeta(
            variant="vicuna-7b",
            version=1,
            repo="TrustSafeAI/RADAR-Vicuna-7B",
            revision="4ff1f23a69a36aa1df47b0933be6279f1b896c9b",
            reference="https://huggingface.co/TrustSafeAI/RADAR-Vicuna-7B",
            license="non-commercial",
            batch_size=64,
            mixed=False,
            ai_index=0,  # its Space's app.py: softmax[:, 0] is "AI-generated"
            temperature=1.0,
            dtype="float32",
            autocast=None,
            max_length=512,  # its Space's app.py
            cut=0.5,  # no stated cut: the larger of its two probabilities
        )
