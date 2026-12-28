"""Detector variants side by side: a row each, a column the mean over the eval sets placed in it."""

from collections.abc import Mapping

import polars as pl

from aidbench.detector import Desc
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.report import AUROC, FLAGGED, FOOTNOTE, STALE
from aidbench.table import Table

TPR, LOOSE = TprAtFpr(fpr=0.01).name(), TprAtFpr(fpr=0.05).name()
F1 = MacroF1().name()  # of a three-way verdict: a binary detector has none
# the columns shown with their standard error, and the column of it: a frame's names are unique
ERRORS = {TPR: "±", LOOSE: f"± {LOOSE}"}
VARIANT = ["detector", "variant"]


class Leaderboard:
    def __init__(
        self,
        results: pl.DataFrame,
        descs: Mapping[tuple[str, str], Desc] | None = None,
        least: int = 100,
    ) -> None:
        """The variants of a `Report.results` frame, ranked. A set counts in the columns of its
        task's place, `leaderboard` in the frame, and in none without one; a class column needs
        `least` rows. `descs` are of the variants the code has, by detector and variant: a row
        has its name and size from there, and without one its detector and variant, and no
        size."""
        scope, metric = pl.col("scope").cast(pl.String), pl.col("metric")
        ai = scope.is_in(["edited", "generated"])
        place = pl.col("leaderboard")  # of the row's task; null for a task off the leaderboard
        strict = place == "fpr1"
        cut = place.is_in(["fpr1", "fpr5"])  # the sets with a cut on their own humans
        column = (
            pl.when((metric == TPR) & strict & (scope == "all"))
            .then(metric)
            .when(metric.is_in([LOOSE, AUROC, F1]) & cut & (scope == "all"))
            .then(metric)
            .when((metric == TPR) & strict & ai & (pl.col("n") >= least))
            .then(metric + " " + scope)
            .when((metric == FLAGGED) & (cut | (place == "human")) & (scope == "human"))
            .then(pl.lit(f"{FLAGGED} human"))
            .when((metric == FLAGGED) & (place == "humanizer") & ai)
            .then(pl.lit(f"{FLAGGED} humanized"))
            .when((metric == FLAGGED) & (cut | (place == "ai")) & ai)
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
        described = pl.DataFrame(
            [(*variant, desc.name or None, desc.size) for variant, desc in (descs or {}).items()],
            schema={**dict.fromkeys(VARIANT, pl.String), "name": pl.String, "size": pl.String},
            orient="row",
        )
        errors = (
            means.filter(pl.col("column").is_in(list(ERRORS)))
            .with_columns(pl.col("column").replace_strict(ERRORS))
            .pivot(on="column", index=VARIANT, values="error")
        )
        frame = (
            results.group_by(VARIANT)
            .agg(pl.col("stale").any())
            .join(described, on=VARIANT, how="left")
            .with_columns(name=pl.coalesce("name", pl.format("{} {}", *VARIANT)))
            .join(means.pivot(on="column", index=VARIANT, values="value"), on=VARIANT, how="left")
            .join(errors, on=VARIANT, how="left")
        )
        self.shown = [  # the metric columns: of every AI row, by class, by the detector's verdict
            name
            for name in [
                TPR,
                ERRORS[TPR],  # its standard error, from the sampling of rows
                LOOSE,
                ERRORS[LOOSE],
                AUROC,
                f"{TPR} generated",
                f"{TPR} edited",
                f"{FLAGGED} human",
                f"{FLAGGED} ai",
                f"{FLAGGED} humanized",
                F1,
            ]
            if name in frame.columns
        ]
        self.frame = (  # a row per variant, a null where it has no value
            frame.select(*VARIANT, "name", "size", "stale", *self.shown)
            .sort(VARIANT)
            .sort(
                [name for name in [TPR, LOOSE, AUROC] if name in self.shown],
                descending=True,
                nulls_last=True,
                maintain_order=True,
            )
        )
        self.sets: dict[str, int] = dict(sets.iter_rows())  # the eval sets of each column

    def table(self) -> Table:
        """A row per variant under its name and †, then its size; the sets of each column as
        the footer."""
        mark = pl.when("stale").then(pl.lit(STALE)).otherwise(pl.lit(""))
        return Table(
            self.frame.select(
                pl.format("{}{}", "name", mark).alias("detector"), "size", *self.shown
            ),
            footer=["sets", "", *[self.sets.get(name, "") for name in self.shown]],
            note=FOOTNOTE if self.frame["stale"].any() else "",
            keys=[
                f"{detector}/{variant}" for detector, variant in self.frame.select(VARIANT).rows()
            ],
        )
