"""A task: rows of one split of a source, the metrics reported on them by class scope, and its
place on the leaderboard."""

from typing import Literal, Self

import polars as pl
from pydantic import BaseModel, model_validator

from aidbench.detector import Metadata
from aidbench.metric import Metric
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.bypass import Bypass
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr

SCOPE = pl.Enum(["all", "human", "edited", "generated"])  # `all`, or the rows of one `cls`
# where a task counts on the leaderboard: at a 1% or a 5% cut on its own humans, by the flag
# rate of its humans or of its AI rows alone, or as humanizer rewrites
Place = Literal["fpr1", "fpr5", "human", "ai", "humanizer"]
NEEDS: dict[Place, list[Metric]] = {  # what a task of a place reports, with whatever else
    "fpr1": [TprAtFpr(fpr=0.01), TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
    "fpr5": [TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
    "human": [Flagged()],
    "ai": [Flagged()],
    "humanizer": [Bypass(), Flagged()],
}
RESULTS = pl.Schema(
    {
        "scope": SCOPE,
        "metric": pl.String,
        "n": pl.Int64,  # the rows the value is of
        "value": pl.Float64,
        "error": pl.Float64,  # its standard error; null for a metric that estimates none
    }
)


class Task(BaseModel, frozen=True, arbitrary_types_allowed=True):
    name: str
    split: str
    lead: Metric  # the main one: the report has a table per lead, a row per task
    metrics: list[Metric]  # the others
    leaderboard: Place | None  # the columns it counts in; None: in none, it has its board only
    where: pl.Expr = pl.lit(True)  # the rows of the split on the task

    @model_validator(mode="after")
    def placed(self) -> Self:
        """A task on the leaderboard reports what its place needs."""
        if self.leaderboard is not None:
            reported = {metric.name() for metric in self.reported()}
            missing = [m.name() for m in NEEDS[self.leaderboard] if m.name() not in reported]
            if missing:
                raise ValueError(
                    f"task {self.name}: on the leaderboard as {self.leaderboard} it must "
                    f"report {', '.join(missing)}"
                )
        return self

    def reported(self) -> list[Metric]:
        """The lead, then the other metrics."""
        return [self.lead, *self.metrics]

    def rows(self, split: pl.DataFrame) -> pl.DataFrame:
        """The rows of its split on the task, without their text: what the metrics read."""
        return split.filter(self.where).drop("text")

    def evaluate(
        self, rows: pl.DataFrame, readouts: pl.DataFrame, detector: Metadata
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
        parts = []
        for metric in self.reported():
            if not metric.applies(detector):
                continue
            found = metric.compute(joined).with_columns(metric=pl.lit(metric.name()))
            if "error" not in found.columns:
                found = found.with_columns(error=pl.lit(None, pl.Float64))
            parts.append(found.select(RESULTS.names()).cast(RESULTS).sort("scope"))
        return pl.concat(parts).drop_nulls("value")
