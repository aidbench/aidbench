import polars as pl

from aidbench.metric import NONE, Metric


class TprAtFpr(Metric, frozen=True):
    """The share of AI above the cut that flags `fpr` of the task's humans: `all` and per class."""

    fpr: float

    def name(self) -> str:
        return f"tpr@{self.fpr * 100:g}%fpr"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        human = rows.filter(pl.col("cls") == "human")["score"]
        if human.is_empty():
            return NONE
        # the cut is an estimate too: the share of humans above it is off by `spread`
        spread = (self.fpr * (1 - self.fpr) / len(human)) ** 0.5
        value, low, high = [
            (pl.col("score") > pl.lit(human.quantile(1 - fpr, "higher"), pl.Float64)).mean()
            for fpr in (self.fpr, max(self.fpr - spread, 0.0), min(self.fpr + spread, 1.0))
        ]
        ai = rows.filter(pl.col("cls") != "human")
        by = pl.concat(
            [
                ai.select("score", scope=pl.lit("all")),
                ai.select("score", scope=pl.col("cls").cast(pl.String)),
            ]
        ).group_by("scope")
        found = by.agg(n=pl.len(), value=value, low=low, high=high)
        counted = pl.col("value") * (1 - pl.col("value")) / pl.col("n")  # the AI rows are a sample
        moved = ((pl.col("high") - pl.col("low")) / 2) ** 2  # the tpr one `spread` either way
        return found.select("scope", "n", "value", error=(counted + moved).sqrt())
