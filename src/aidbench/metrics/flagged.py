import polars as pl

from aidbench.metric import Metric


class Flagged(Metric, frozen=True):
    """Per class, the share the detector's own verdict doesn't call human: fpr on humans,
    recall on AI."""

    def name(self) -> str:
        return "flagged"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        by = rows.group_by(scope=pl.col("cls").cast(pl.String))
        return by.agg(n=pl.len(), value=(pl.col("verdict") != "human").mean())
