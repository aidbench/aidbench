"""MELD v9.1 (anonymous review repo): Ettin-1B with a prototype head scoring every token, a
text's score the mean of its top tokens'. AI above the 1% FPR cut of its `meld_config.json`."""

from datetime import date

import polars as pl
import torch

from aidbench.detector import Desc, Detector, Link
from aidbench.detectors.meld.model import Scorer, Windows


class MeldDesc(Desc, frozen=True):
    repo: str
    revision: str
    max_length: int  # tokens of a window with CLS and SEP; windows do not overlap


class Meld(Detector[Windows]):
    def desc(self) -> MeldDesc:
        return MeldDesc(
            variant="v9.1",
            version=1,
            name="MELD v9.1",
            size="1B",
            repo="anon-review-meld-2026/meld",
            revision="1f6b099630b909a11fb9257f682c1eb41ba1f183",
            base="jhu-clsp/ettin-encoder-1b",
            released=date(2026, 11, 30),
            links=[
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2605.06903",
                    title="Li et al., arXiv 2026",
                ),
                Link(kind="demo", url="https://huggingface.co/spaces/anon-review-meld-2026/meld"),
            ],
            license="MIT",
            batch_size=16,  # texts per predict, and windows per forward pass
            mixed=False,
            max_length=2048,
        )

    def load(self, device: torch.device) -> None:
        desc = self.desc()
        self.scorer = Scorer(desc.repo, desc.revision, desc.max_length, desc.batch_size, device)

    def prepare(self, texts: list[str]) -> Windows:
        return self.scorer.prepare(texts)

    def predict(self, batch: Windows) -> pl.DataFrame:
        ai = pl.col("score") > self.scorer.cut
        return pl.DataFrame({"score": self.scorer.score(batch)}).with_columns(
            verdict=self.binary(ai)
        )
