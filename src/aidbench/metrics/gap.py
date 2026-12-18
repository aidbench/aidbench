import polars as pl

from aidbench.metric import NONE, Metric


class Gap(Metric, frozen=True):
    """1 - mean |amount - target|; with `by`, over the means of each group."""

    target: str
    by: str | None

    def name(self) -> str:
        return "1-gap"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        judged = rows.drop_nulls("amount")
        if judged.is_empty():
            return NONE
        if self.by is not None:
            judged = judged.group_by(self.by).agg(pl.col("amount", self.target).mean())
        gap = (pl.col("amount") - pl.col(self.target)).abs().mean()
        return judged.select(scope=pl.lit("all"), n=pl.lit(len(rows)), value=1 - gap)
