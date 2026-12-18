"""Desklib v1.01: DeBERTa-v3-large trained on RAID, mean pooling and one logit, P(AI)."""

import torch
from transformers import AutoTokenizer

from aidbench.classifier import Classifier, ClassifierMeta
from aidbench.detectors.desklib.model import DesklibModel


class Desklib(Classifier):
    def meta(self) -> ClassifierMeta:
        return ClassifierMeta(
            variant="deberta-v3-large",
            version=1,
            repo="desklib/ai-text-detector-v1.01",
            revision="5fdea974cd4287c61674951ec78803aa274e2fb7",
            reference="https://huggingface.co/desklib/ai-text-detector-v1.01",
            license="MIT",
            batch_size=32,
            mixed=False,
            ai_index=0,  # its one logit
            temperature=1.0,
            dtype="float32",
            autocast=None,
            max_length=768,  # its predict_single_text(max_len=768)
            cut=0.5,  # predict_single_text(threshold=0.5)
        )

    def load(self, device: torch.device) -> None:
        """Its card's own model class, not an `AutoModelForSequenceClassification`."""
        meta = self.meta()
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(meta.repo, revision=meta.revision)  # ty: ignore[invalid-assignment]
        self.model = DesklibModel(meta.repo, meta.revision).to(device).eval()
