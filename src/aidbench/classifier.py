"""A detector that is a sequence classifier on the HF hub, run as its authors do: their text
cleanup if any, maximum length, precision, score and cut."""

from abc import abstractmethod

import numpy as np
import polars as pl
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from aidbench.detector import Detector, DetectorMeta


class ClassifierMeta(DetectorMeta, frozen=True):
    repo: str
    revision: str
    subfolder: str | None = None  # of the repo, where the weights and the tokenizer are
    ai_index: int  # the AI class among the logits
    temperature: float  # logits are divided by it
    dtype: str  # of the weights as run
    autocast: str | None  # the forward pass under torch.autocast to this dtype
    max_length: int  # tokens; longer texts are truncated
    cut: float | None  # a score above it says ai; None: its authors ship no verdict


class Classifier(Detector[dict[str, torch.Tensor]]):
    @abstractmethod
    def meta(self) -> ClassifierMeta: ...

    def load(self, device: torch.device) -> None:
        meta = self.meta()
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            meta.repo, revision=meta.revision, subfolder=meta.subfolder or ""
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            meta.repo,
            revision=meta.revision,
            subfolder=meta.subfolder or "",
            dtype=getattr(torch, meta.dtype),
        )
        self.model.to(device).eval()

    def clean(self, text: str) -> str:
        """The text as the model reads it: as is, unless its authors preprocess it."""
        return text

    def score(self, logits: np.ndarray) -> np.ndarray:
        """P(AI): the softmax at `ai_index` of the logits over the temperature, the sigmoid of a
        one-logit head."""
        meta = self.meta()
        z = logits / meta.temperature
        if z.shape[1] == 1:
            return 1 / (1 + np.exp(-z[:, 0]))
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e[:, meta.ai_index] / e.sum(axis=1)

    def prepare(self, texts: list[str]) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            [self.clean(text) for text in texts],
            truncation=True,
            max_length=self.meta().max_length,
            padding=True,
            return_tensors="pt",
        )
        return dict(enc)

    def predict(self, batch: dict[str, torch.Tensor]) -> pl.DataFrame:
        meta = self.meta()
        autocast = torch.autocast(
            batch["input_ids"].device.type,
            dtype=getattr(torch, meta.autocast or meta.dtype),
            enabled=meta.autocast is not None,
        )
        with torch.inference_mode(), autocast:
            logits = self.model(**batch).logits.float().cpu().numpy()
        out = pl.DataFrame({"score": self.score(logits)})
        if meta.cut is None:
            return out
        return out.with_columns(verdict=self.binary(pl.col("score") > meta.cut))
