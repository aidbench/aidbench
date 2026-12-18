"""A task: rows of one split of a source and the metrics reported on them, by class scope."""

import polars as pl
from pydantic import BaseModel

from aidbench.detector import DetectorMeta
from aidbench.metric import Metric

SCOPE = pl.Enum(["all", "human", "edited", "generated"])  # `all`, or the rows of one `cls`
RESULTS = pl.Schema({"scope": SCOPE, "metric": pl.String, "n": pl.Int64, "value": pl.Float64})


class Task(BaseModel, frozen=True, arbitrary_types_allowed=True):
    name: str
    split: str
    metrics: list[Metric]
    where: pl.Expr = pl.lit(True)  # the rows of the split on the task

    def evaluate(
        self, rows: pl.DataFrame, readouts: pl.DataFrame, detector: DetectorMeta
    ) -> pl.DataFrame:
        """`RESULTS` of a split's rows and a detector's readouts, joined on `sample_id`: the
        metrics that apply to the detector, in the task's order, each by scope."""
        joined = rows.filter(self.where).join(readouts, on="sample_id", how="left", validate="1:1")
        unscored = joined["score"].null_count()
        if unscored:
            raise ValueError(f"task {self.name}: {unscored} of {len(joined)} rows have no readout")
        parts = [
            metric.compute(joined)
            .with_columns(metric=pl.lit(metric.name()))
            .select(RESULTS.names())
            .cast(RESULTS)
            .sort("scope")
            for metric in self.metrics
            if metric.applies(detector)
        ]
        return pl.concat(parts).drop_nulls("value")
