"""Detector variants side by side: a row each, a column the mean over the eval sets reporting it."""

import polars as pl
from rich.console import Console

from aidbench.metrics.bypass import Bypass
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.report import AUROC, FLAGGED, FOOTNOTE, STALE, Report

TPR, LOOSE = TprAtFpr(fpr=0.01).name(), TprAtFpr(fpr=0.05).name()
VARIANT = ["detector", "variant"]


class Leaderboard:
    def __init__(self, results: pl.DataFrame, least: int = 100) -> None:
        """The variants of a `Report.results` frame, ranked; a class column needs `least` rows."""
        scope, metric = pl.col("scope").cast(pl.String), pl.col("metric")
        ai = scope.is_in(["edited", "generated"])
        humanized = results.filter(metric == Bypass().name())[
            "task"
        ].unique()  # the sets reporting it
        column = (
            pl.when(metric.is_in([TPR, LOOSE, AUROC]) & (scope == "all"))
            .then(metric)
            .when((metric == TPR) & ai & (pl.col("n") >= least))
            .then(metric + " " + scope)
            .when((metric == FLAGGED) & (scope == "human"))
            .then(pl.lit(f"{FLAGGED} human"))
            .when((metric == FLAGGED) & ai & pl.col("task").is_in(humanized.implode()))
            .then(pl.lit(f"{FLAGGED} humanized"))
            .when((metric == FLAGGED) & ai)
            .then(pl.lit(f"{FLAGGED} ai"))
        )
        # a value per variant, set and column: the classes of an AI flag rate weigh by their rows
        cells = (
            results.with_columns(column=column)
            .drop_nulls("column")
            .group_by(*VARIANT, "column", "task")
            .agg(
                value=(pl.col("value") * pl.col("n")).sum() / pl.col("n").sum(),
                error=pl.col("error").first(),
            )
        )
        sets = cells.group_by("column").agg(sets=pl.col("task").n_unique())
        whole = pl.len() == pl.col("sets").first()  # a mean is of every set of the column, or none
        means = (
            cells.join(sets, on="column")
            .group_by(*VARIANT, "column")
            .agg(
                value=pl.when(whole).then(pl.col("value").mean()),
                error=pl.when(whole).then((pl.col("error") ** 2).sum().sqrt() / pl.len()),
            )
        )
        frame = (
            results.group_by(VARIANT)
            .agg(pl.col("stale").any())
            .join(means.pivot(on="column", index=VARIANT, values="value"), on=VARIANT, how="left")
            .join(
                means.filter(column=TPR).select(*VARIANT, pl.col("error").alias("±")),
                on=VARIANT,
                how="left",
            )
        )
        shown = [
            name
            for name in [
                TPR,
                "±",  # its standard error, from the sampling of rows
                f"{TPR} generated",
                f"{TPR} edited",
                LOOSE,
                AUROC,
                f"{FLAGGED} human",
                f"{FLAGGED} ai",
                f"{FLAGGED} humanized",
            ]
            if name in frame.columns
        ]
        self.frame = (  # a row per variant, a null where it has no value
            frame.select(*VARIANT, "stale", *shown)
            .sort(VARIANT)
            .sort(
                [name for name in [TPR, LOOSE, AUROC] if name in shown],
                descending=True,
                nulls_last=True,
                maintain_order=True,
            )
        )
        self.sets: dict[str, int] = dict(sets.iter_rows())  # the eval sets of each column

    def table(self) -> pl.DataFrame:
        """The frame as text, for either format: a row per variant, then the sets of each column."""
        shown = self.frame.columns[3:]
        rows = [
            [f"{detector} {variant}{STALE if stale else ''}", *[Report.text(c) for c in cells]]
            for detector, variant, stale, *cells in self.frame.rows()
        ]
        rows.append(["sets", *[str(self.sets.get(name, "")) for name in shown]])
        return pl.DataFrame(rows, schema=["detector", *shown], orient="row")

    def show(self, console: Console) -> None:
        """The table for a terminal, a word of a column's name per line."""
        table = self.table()
        console.print(
            Report.ascii(table.rename({name: name.replace(" ", "\n") for name in table.columns}))
        )
        if self.frame["stale"].any():
            console.print(FOOTNOTE)

    def markdown(self) -> str:
        table = Report.pipes(self.table())
        return f"{table}\n\n{FOOTNOTE}" if self.frame["stale"].any() else table
