"""MELD v9.1 (anonymous review repo): Ettin-1B with a prototype head scoring every token, a
text's score the mean of its top tokens'. AI above the 1% FPR cut of its `meld_config.json`."""

import polars as pl
import torch

from aidbench.detector import Detector, DetectorMeta
from aidbench.detectors.meld.model import Scorer, Windows


class MeldMeta(DetectorMeta, frozen=True):
    repo: str
    revision: str
    max_length: int  # tokens of a window with CLS and SEP; windows do not overlap


class Meld(Detector[Windows]):
    def meta(self) -> MeldMeta:
        return MeldMeta(
            variant="v9.1",
            version=1,
            repo="anon-review-meld-2026/meld",
            revision="1f6b099630b909a11fb9257f682c1eb41ba1f183",
            reference="https://huggingface.co/anon-review-meld-2026/meld",
            license="MIT",
            batch_size=16,  # texts per predict, and windows per forward pass
            mixed=False,
            max_length=2048,
        )

    def load(self, device: torch.device) -> None:
        meta = self.meta()
        self.scorer = Scorer(meta.repo, meta.revision, meta.max_length, meta.batch_size, device)

    def prepare(self, texts: list[str]) -> Windows:
        return self.scorer.prepare(texts)

    def predict(self, batch: Windows) -> pl.DataFrame:
        ai = pl.col("score") > self.scorer.cut
        return pl.DataFrame({"score": self.scorer.score(batch)}).with_columns(
            verdict=self.binary(ai)
        )
