"""slop-score (EQ-Bench): overused words, trigrams and "not X, but Y" patterns; no model."""

from typing import Literal

import polars as pl
import torch

from aidbench.detector import Desc, Detector, Link
from aidbench.detectors.slopscore.model import Scorer

type Part = Literal["words", "contrast", "trigrams"]


class SlopScoreDesc(Desc, frozen=True):
    weights: dict[Part, float]
    ranges: dict[Part, tuple[float, float]]  # upstream leaderboard's min and max, widened by 10%
    cut: float  # upstream's verdict: slop above it
    contrast_stages: list[int]  # stage 2 needs wink-pos-tagger, which is JS only


class SlopScore(Detector[list[float]]):
    def desc(self) -> SlopScoreDesc:
        return SlopScoreDesc(
            variant="base",
            version=2,
            name="slop-score",
            repo=None,
            revision=None,
            links=[
                Link(
                    kind="code",
                    url="https://github.com/sam-paech/slop-score/tree/289264ab2a0df1358ef81ced3c259610ea709514",
                ),
                Link(kind="demo", url="https://eqbench.com/slop-score.html"),
            ],
            license="MIT",
            batch_size=256,
            mixed=False,
            weights={"words": 0.6, "contrast": 0.25, "trigrams": 0.15},
            ranges={
                "words": (2.1214882577844882, 43.924784489934034),
                "contrast": (-0.0323480255696472, 0.8881555162544392),
                "trigrams": (-0.027052241145113065, 1.2293612202273094),
            },
            cut=25.0,
            contrast_stages=[1],
        )

    def load(self, device: torch.device) -> None:
        """Ignores `device`: regexes and set lookups, in the loader processes."""
        desc = self.desc()
        self.cut = desc.cut
        self.scorer = Scorer(dict(desc.weights), dict(desc.ranges))

    def prepare(self, texts: list[str]) -> list[float]:
        return [self.scorer.score(text) for text in texts]

    def predict(self, batch: list[float]) -> pl.DataFrame:
        ai = pl.col("score") > self.cut
        return pl.DataFrame({"score": batch}).with_columns(verdict=self.binary(ai))
