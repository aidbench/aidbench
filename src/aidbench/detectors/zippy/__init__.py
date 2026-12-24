"""ZipPy (Thinkst): how much better a text compresses after a corpus of AI text; no model."""

import polars as pl
import torch

from aidbench.detector import Detector, DetectorMeta


class ZippyMeta(DetectorMeta, frozen=True):
    preset: int  # of LZMA
    chunk_size: int  # chars per scored chunk


class Zippy(Detector[list[float]]):
    def meta(self) -> ZippyMeta:
        return ZippyMeta(
            variant="lzma",
            version=2,
            repo=None,
            revision=None,
            reference="https://pypi.org/project/thinkst-zippy/0.1.3/",
            license="MIT",
            batch_size=256,
            mixed=False,
            preset=4,
            chunk_size=1500,
        )

    def load(self, device: torch.device) -> None:
        """Ignores `device`: the loader processes compress the chunks."""
        from aidbench.detectors.zippy.model import Scorer

        meta = self.meta()
        self.scorer = Scorer(meta.preset, meta.chunk_size)

    def prepare(self, texts: list[str]) -> list[float]:
        return [self.scorer.score(text) for text in texts]

    def predict(self, batch: list[float]) -> pl.DataFrame:
        return pl.DataFrame({"score": batch}).with_columns(verdict=self.binary(pl.col("score") > 0))
