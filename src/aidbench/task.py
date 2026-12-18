"""A task: rows of one split of a source, put into groups, and the metrics reported per group."""

import polars as pl
from pydantic import BaseModel

from aidbench.metric import Metric

RESULTS = pl.Schema(
    {
        "group": pl.String,
        "ai": pl.Boolean,  # null on a group with both human and AI rows
        "metric": pl.String,
        "n": pl.Int64,
        "value": pl.Float64,
    }
)


class Task(BaseModel, frozen=True, arbitrary_types_allowed=True):
    name: str
    split: str
    group: pl.Expr  # a row's group
    metrics: list[Metric]
    where: pl.Expr = pl.lit(True)  # the rows of the split on the task
    ai: pl.Expr = pl.col("cls") != "human"  # the rows counted as AI

    def evaluate(self, rows: pl.DataFrame, readouts: pl.DataFrame) -> pl.DataFrame:
        """`RESULTS` of a split's rows and a detector's readouts, joined on `sample_id`."""
        joined = rows.filter(self.where).join(readouts, on="sample_id", how="left", validate="1:1")
        unscored = joined["score"].null_count()
        if unscored:
            raise ValueError(f"task {self.name}: {unscored} of {len(joined)} rows have no readout")
        joined = joined.with_columns(group=self.group.cast(pl.String), ai=self.ai)
        kinds = joined.group_by("group").agg(
            ai=pl.when(pl.col("ai").all()).then(True).when(~pl.col("ai").any()).then(False)
        )
        parts = [
            metric.compute(joined)
            .with_columns(metric=pl.lit(metric.name()))
            .cast({"n": pl.Int64, "value": pl.Float64})
            for metric in self.metrics
        ]
        return (
            pl.concat(parts, how="diagonal")
            .drop_nulls("value")
            .join(kinds, on="group", how="left")
            .select(RESULTS.names())
            .cast(RESULTS)
            .sort("ai", "group", "metric", nulls_last=True)
        )
