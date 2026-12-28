"""A source built locally: each row's text is its class and its share of AI words."""

import polars as pl

from aidbench.metrics.auroc import Auroc
from aidbench.metrics.bypass import Bypass
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.gap import Gap
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.spearman import Spearman
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Source, SourceMeta
from aidbench.task import Task

ROWS = [("human", 0.0)] * 4 + [("edited", 0.25), ("edited", 0.5), ("generated", 1.0)]


class Toy(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="toy",
            description="tests",
            upstream=["tests"],
            revision=None,
            license="Apache-2.0",
            citation="",
            splits=["test", "extra"],
            snapshot=None,
        )

    def columns(self) -> pl.Schema:
        return pl.Schema({"distance": pl.Float32})

    def build(self, split: str) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "sample_id": [f"toy:{split}:{i}" for i in range(len(ROWS))],
                "text": [f"{cls} {share}" for cls, share in ROWS],
                "cls": [cls for cls, _ in ROWS],
                "condition": [cls for cls, _ in ROWS],
                "distance": [share for _, share in ROWS],
            }
        )

    def tasks(self) -> list[Task]:
        rates = [Auroc(), Flagged(), MacroF1()]
        return [
            Task(
                name="toy",
                split="test",
                lead=TprAtFpr(fpr=0.01),
                metrics=[TprAtFpr(fpr=0.05), *rates],
                leaderboard="fpr1",
            ),
            Task(
                name="toy-extra",
                split="extra",
                lead=TprAtFpr(fpr=0.05),
                metrics=rates,
                leaderboard="fpr5",
            ),
            Task(
                name="toy-edits",
                split="test",
                lead=Spearman(readout="amount", target="distance"),
                metrics=[Gap(target="distance", by=None)],
                leaderboard=None,
            ),
            Task(
                name="toy-ai",
                split="test",
                lead=Bypass(),
                metrics=[Flagged()],
                leaderboard="humanizer",
                where=pl.col("cls") == "generated",
            ),
        ]
