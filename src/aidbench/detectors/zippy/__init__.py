"""ZipPy (Thinkst): how much better a text compresses after a corpus of AI text; no model."""

import polars as pl
import torch

from aidbench.detector import Desc, Detector, Link


class ZippyDesc(Desc, frozen=True):
    preset: int  # of LZMA
    chunk_size: int  # chars per scored chunk


class Zippy(Detector[list[float]]):
    def desc(self) -> ZippyDesc:
        return ZippyDesc(
            variant="lzma",
            version=2,
            name="ZipPy",
            repo=None,
            revision=None,
            links=[
                Link(
                    kind="blog",
                    url="https://blog.thinkst.com/2023/06/meet-zippy-a-fast-ai-llm-text-detector.html",
                ),
                Link(kind="code", url="https://pypi.org/project/thinkst-zippy/0.1.3/"),  # as run
                Link(kind="code", url="https://github.com/thinkst/zippy"),
            ],
            license="MIT",
            batch_size=256,
            mixed=False,
            preset=4,
            chunk_size=1500,
        )

    def load(self, device: torch.device) -> None:
        """Ignores `device`: the loader processes compress the chunks."""
        from aidbench.detectors.zippy.model import Scorer

        desc = self.desc()
        self.scorer = Scorer(desc.preset, desc.chunk_size)

    def prepare(self, texts: list[str]) -> list[float]:
        return [self.scorer.score(text) for text in texts]

    def predict(self, batch: list[float]) -> pl.DataFrame:
        return pl.DataFrame({"score": batch}).with_columns(verdict=self.binary(pl.col("score") > 0))
