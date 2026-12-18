import polars as pl

from aidbench.metric import Metric


class RecallAtFpr(Metric, frozen=True):
    """Per AI group, the share scored above the cut that flags `fpr` of all the task's humans."""

    fpr: float

    def name(self) -> str:
        return f"recall@{self.fpr:.0%}fpr"

    def describe(self) -> str:
        return f"share of AI rows scored above the cut that flags {self.fpr:.0%} of human rows"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        human = rows.filter(~pl.col("ai"))["score"]
        if human.is_empty():
            return pl.DataFrame(schema={"group": pl.String, "n": pl.Int64, "value": pl.Float64})
        cut = human.quantile(1 - self.fpr, "higher")
        caught = pl.col("score") > pl.lit(cut, pl.Float64)
        return rows.filter("ai").group_by("group").agg(n=pl.len(), value=caught.mean())
