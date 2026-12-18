"""A detector that is a sequence classifier on the HF hub, run as its authors do: the raw text,
their maximum length, their temperature and cut."""

from abc import abstractmethod

import polars as pl

from aidbench.detector import Detector, DetectorMeta


class ClassifierMeta(DetectorMeta, frozen=True):
    repo: str
    revision: str
    ai_index: int  # the AI class among the logits
    temperature: float  # logits are divided by it
    dtype: str  # of the weights as run
    max_length: int  # tokens; longer texts are truncated
    cut: float  # a P(AI) above it says ai


class Classifier(Detector):
    @abstractmethod
    def meta(self) -> ClassifierMeta: ...

    def load(self, device: str) -> None:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            PreTrainedTokenizerBase,
        )

        meta = self.meta()
        self.device = device
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            meta.repo, revision=meta.revision
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            meta.repo, revision=meta.revision, dtype=getattr(torch, meta.dtype)
        )
        self.model.to(device).eval()

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        import torch

        meta = self.meta()
        enc = self.tokenizer(
            rows["text"].to_list(),
            truncation=True,
            max_length=meta.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            logits = self.model(**enc).logits.float() / meta.temperature
        if logits.shape[1] == 1:  # a num_labels=1 head, trained through a sigmoid
            score = logits[:, 0].sigmoid()
        else:
            score = logits.softmax(dim=1)[:, meta.ai_index]
        ai = pl.col("score") > meta.cut
        return pl.DataFrame({"score": score.cpu().numpy()}).with_columns(
            verdict=pl.when(ai).then(pl.lit("ai")).otherwise(pl.lit("human"))
        )
