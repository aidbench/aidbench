import polars as pl

from aidbench.metric import NONE, Metric


class Bypass(Metric, frozen=True):
    """1 - mean AI share: the `amount`, or the verdict when there is none."""

    def name(self) -> str:
        return "bypass"

    def higher(self, scope: str) -> bool:
        return False  # a bypass is missed AI

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        ai = pl.coalesce("amount", (pl.col("verdict") != "human").cast(pl.Float64))
        judged = rows.select(ai=ai).drop_nulls()
        if judged.is_empty():
            return NONE
        return judged.select(scope=pl.lit("all"), n=pl.len(), value=1 - pl.col("ai").mean())
