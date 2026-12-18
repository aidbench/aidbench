"""ZipPy (Thinkst): how much better a text compresses after a corpus of AI text; no model."""

import os
from concurrent.futures import ThreadPoolExecutor

import polars as pl
import torch

from aidbench.detector import Detector, DetectorMeta


class ZippyMeta(DetectorMeta, frozen=True):
    preset: int  # of LZMA
    chunk_size: int  # chars per scored chunk


class Zippy(Detector):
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
        """Ignores `device`: chunks are compressed on CPU threads, as LZMA frees the GIL."""
        from aidbench.detectors.zippy.model import Scorer

        meta = self.meta()
        self.scorer = Scorer(meta.preset, meta.chunk_size)
        self.pool = ThreadPoolExecutor(os.cpu_count())

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        scores = list(self.pool.map(self.scorer.score, rows["text"]))
        ai = pl.col("score") > 0
        return pl.DataFrame({"score": scores}).with_columns(
            verdict=pl.when(ai).then(pl.lit("ai")).otherwise(pl.lit("human"))
        )
