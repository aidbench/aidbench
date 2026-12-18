import polars as pl

from aidbench.metric import Metric


class FlagRate(Metric, frozen=True):
    """Per group, the share the detector's own verdict flags: fpr on humans, recall on AI."""

    def name(self) -> str:
        return "flag_rate"

    def describe(self) -> str:
        return "share the detector's own verdict flags; on human rows, its false positive rate"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        cells = rows.group_by("group").agg(
            n=pl.len(), value=pl.col("flag").mean(), mixed=pl.col("ai").n_unique() > 1
        )
        if cells["mixed"].any():
            raise ValueError(f"flag rate: groups with human and AI rows {cells.filter('mixed')}")
        return cells.drop("mixed")
