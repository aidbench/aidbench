import polars as pl

from aidbench.metric import NONE, Metric


class TprAtFpr(Metric, frozen=True):
    """Per AI class, the share scored above the cut that flags `fpr` of the task's humans."""

    fpr: float

    def name(self) -> str:
        return f"tpr@{self.fpr * 100:g}%fpr"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        human = rows.filter(pl.col("cls") == "human")["score"]
        if human.is_empty():
            return NONE
        cut = human.quantile(1 - self.fpr, "higher")
        caught = pl.col("score") > pl.lit(cut, pl.Float64)
        return (
            rows.filter(pl.col("cls") != "human")
            .group_by(scope=pl.col("cls").cast(pl.String))
            .agg(n=pl.len(), value=caught.mean())
        )
