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
    lead: Metric  # sorts the board: one value per detector, in one scope
    metrics: list[Metric]  # the board's other columns
    where: pl.Expr = pl.lit(True)  # the rows of the split on the task

    def reported(self) -> list[Metric]:
        """The lead, then the other metrics: the board's columns in order."""
        return [self.lead, *self.metrics]

    def rows(self, split: pl.DataFrame) -> pl.DataFrame:
        """The rows of its split on the task, without their text: what the metrics read."""
        return split.filter(self.where).drop("text")

    def evaluate(
        self, rows: pl.DataFrame, readouts: pl.DataFrame, detector: DetectorMeta
    ) -> pl.DataFrame:
        """`RESULTS` of the task's `rows` and a detector's readouts, joined on `sample_id`: the
        metrics that apply to the detector, in the task's order, each by scope."""
        clash = sorted((set(rows.columns) & set(readouts.columns)) - {"sample_id"})
        if clash:
            raise ValueError(f"task {self.name}: the readouts and the rows both have {clash}")
        joined = rows.join(readouts, on="sample_id", how="left", validate="1:1")
        unscored = joined["score"].null_count()
        if unscored:
            raise ValueError(f"task {self.name}: {unscored} of {len(joined)} rows have no readout")
        parts = [
            metric.compute(joined)
            .with_columns(metric=pl.lit(metric.name()))
            .select(RESULTS.names())
            .cast(RESULTS)
            .sort("scope")
            for metric in self.reported()
            if metric.applies(detector)
        ]
        results = pl.concat(parts).drop_nulls("value")
        scopes = results.filter(pl.col("metric") == self.lead.name())["scope"].to_list()
        if len(scopes) > 1:
            raise ValueError(f"task {self.name}: lead {self.lead.name()} gives scopes {scopes}")
        return results
