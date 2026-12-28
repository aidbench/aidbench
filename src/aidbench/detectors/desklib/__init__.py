"""Desklib v1.01: DeBERTa-v3-large trained on RAID, mean pooling and one logit, P(AI)."""

from datetime import date

import torch
from transformers import AutoTokenizer

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link
from aidbench.detectors.desklib.model import DesklibModel


class Desklib(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="deberta-v3-large",
            version=1,
            name="Desklib v1.01",
            size="434M",
            repo="desklib/ai-text-detector-v1.01",
            revision="5fdea974cd4287c61674951ec78803aa274e2fb7",
            base="microsoft/deberta-v3-large",
            released=date(2025, 2, 16),
            links=[
                Link(kind="code", url="https://github.com/desklib/ai-text-detector"),
                Link(kind="demo", url="https://desklib.com/ai-content-detector/"),
            ],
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
        desc = self.desc()
        self.tokenizer = AutoTokenizer.from_pretrained(desc.repo, revision=desc.revision)  # ty: ignore[invalid-assignment]
        self.model = DesklibModel(desc.repo, desc.revision).to(device).eval()
