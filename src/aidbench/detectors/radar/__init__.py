"""RADAR (Hu et al., NeurIPS 2023): RoBERTa-large trained against a Vicuna-7B paraphraser, P(AI)."""

from datetime import date

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link


class Radar(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="vicuna-7b",
            version=1,
            name="RADAR",
            size="355M",
            repo="TrustSafeAI/RADAR-Vicuna-7B",
            revision="4ff1f23a69a36aa1df47b0933be6279f1b896c9b",
            base="FacebookAI/roberta-large",
            released=date(2023, 6, 24),
            links=[
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2307.03838",
                    title="Hu et al., NeurIPS 2023",
                ),
                Link(kind="blog", url="https://research.ibm.com/blog/AI-forensics-attribution"),
                Link(kind="code", url="https://github.com/IBM/RADAR"),
                Link(
                    kind="demo",
                    url="https://huggingface.co/spaces/TrustSafeAI/RADAR-AI-Text-Detector",
                ),
            ],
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
