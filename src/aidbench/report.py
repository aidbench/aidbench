"""The results of detector variants on tasks: one frame, shown as a variant's tables with a row
per eval set, or as a task's board with a row per variant."""

import logging
from collections.abc import Mapping
from dataclasses import replace

import polars as pl

from aidbench.catalog import Catalog
from aidbench.detector import Desc, Detector
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.bypass import Bypass
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.results import Readouts
from aidbench.schema import Schema
from aidbench.table import Table
from aidbench.task import RESULTS, SCOPE

STALE = "†"  # marks an eval set scored by another version than the code's
FOOTNOTE = f"{STALE} scored by another version of the detector than the code's; rerun it"
AUROC, FLAGGED = Auroc().name(), Flagged().name()
LOWER = {f"{FLAGGED} human", Bypass().name()}  # the columns of a board where lower is better
log = logging.getLogger(__name__)


class Report:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        self.loaded: dict[tuple[str, str], int] = {}  # the splits loaded so far: their row counts
        self.kept: dict[str, pl.DataFrame] = {}  # the rows of the tasks on them, without the text

    def rows(self, name: str) -> pl.DataFrame:
        """A task's rows without their text; its split is loaded once, for every task on it."""
        if name not in self.kept:
            source, task = self.catalog.task(name)
            key = (source.meta().name, task.split)
            split = source.load(task.split)
            self.loaded[key] = len(split)
            tasks = [t for s, t in self.catalog.tasks.values() if (s.meta().name, t.split) == key]
            self.kept |= {t.name: t.rows(split) for t in tasks}
        return self.kept[name]

    def results(
        self,
        readouts: list[Readouts],
        tasks: list[str] | None = None,
        detectors: list[Detector] | None = None,
    ) -> pl.DataFrame:
        """`task`, `detector`, `variant`, `stale`, `leaderboard` (the task's place, null for a
        task off it) and `RESULTS`, a row per metric and scope: of `tasks`, or of every task
        with readouts when None. `detectors` are the code's: readouts of a variant not among
        them are skipped, those of another version are `stale`."""
        current = None
        if detectors is not None:
            current = {(d.name(), d.desc().variant): d.desc().version for d in detectors}
        on: dict[tuple[str, str], list[str]] = {}  # the tasks on each split
        for name in tasks or list(self.catalog.tasks):
            source, task = self.catalog.task(name)
            on.setdefault((source.meta().name, task.split), []).append(name)
        latest = {
            (r.stamp.detector, r.stamp.variant, r.stamp.source, r.stamp.split): r for r in readouts
        }
        versions: dict[str, set[int]] = {}  # of each variant's readouts
        parts = []
        for found in latest.values():
            stamp, key = found.stamp, (found.stamp.source, found.stamp.split)
            label = f"{stamp.detector} {stamp.variant}"
            if current is not None and (stamp.detector, stamp.variant) not in current:
                if label not in versions:
                    log.warning(f"{label}: no such detector variant in the code; skipped")
                versions[label] = set()
                continue
            versions.setdefault(label, set()).add(stamp.version)
            if key not in on:
                continue
            rows = {name: self.rows(name) for name in on[key]}  # loads the split
            snapshot = self.catalog.source(stamp.source).meta().snapshot
            revision = snapshot.revision if snapshot else None
            fresh = stamp.model_copy(update={"revision": revision, "rows": self.loaded[key]})
            reason = stamp.stale(fresh)
            if reason is not None:
                log.warning(f"{label} {'/'.join(key)}: {reason}; skipped, rerun it")
                continue
            old = current is not None and stamp.version != current[stamp.detector, stamp.variant]
            for name, kept in rows.items():
                task = self.catalog.task(name)[1]
                results = task.evaluate(kept, found.frame, stamp.metadata)
                labels = {"task": name, "detector": stamp.detector, "variant": stamp.variant}
                parts.append(
                    results.select(
                        *[pl.lit(v).alias(k) for k, v in labels.items()],
                        pl.lit(old).alias("stale"),
                        pl.lit(task.leaderboard, pl.String).alias("leaderboard"),
                        *RESULTS,
                    )
                )
        for label, found in versions.items():
            if len(found) > 1:
                log.warning(f"{label}: splits scored by {len(found)} versions, rerun them")
        schema = pl.Schema(
            {
                "task": pl.String,
                "detector": pl.String,
                "variant": pl.String,
                "stale": pl.Boolean,
                "leaderboard": pl.String,
            }
        )
        return pl.concat(parts) if parts else pl.DataFrame(schema=schema | RESULTS)

    def counts(self, name: str) -> dict[str, int]:
        """A task's rows per class, the classes it has in their order."""
        found = dict(self.rows(name)["cls"].value_counts().iter_rows())
        return {cls: found[cls] for cls in Schema.CLASS.categories if cls in found}

    def tables(self, results: pl.DataFrame) -> list[Table]:
        """The tables of each variant, a title after its detector and variant."""
        tables = []
        by = results.partition_by("detector", "variant", as_dict=True, maintain_order=True)
        for (detector, variant), cells in by.items():
            for table in self.variant(cells):
                tables.append(replace(table, title=f"{detector} {variant}, {table.title}"))
        return tables

    def variant(self, cells: pl.DataFrame) -> list[Table]:
        """One variant's results as titled tables, a row per eval set in the catalog's order: a
        table per lead metric, tpr@fpr first, then the flag rates of the sets without humans and
        of every set's humans. A table without values is left out."""
        found = cells.select("task", "metric", "scope", "value").iter_rows()
        value = {(task, metric, scope): cell for task, metric, scope, cell in found}
        names = [name for name in self.catalog.tasks if name in set(cells["task"])]
        stale = set(cells.filter("stale")["task"])
        counts = {name: self.counts(name) for name in names}
        humans = {name: counts[name].get("human", 0) for name in names}
        total = {name: sum(counts[name].values()) for name in names}
        leads = {name: self.catalog.task(name)[1].lead for name in names}
        shown: list[tuple[str, list[str], dict[str, list]]] = []  # title, sets, columns
        ranked = {lead.name(): lead for lead in leads.values() if lead.name() != FLAGGED}
        for lead in sorted(ranked.values(), key=lambda m: m.fpr if isinstance(m, TprAtFpr) else 1):
            on = [name for name in names if leads[name].name() == lead.name()]
            found = Report.columns(on, lead.name(), value)
            if not found:
                continue
            if isinstance(lead, TprAtFpr):
                cut = f"{lead.fpr * 100:g}%"
                title = f"{lead.name()}: the AI above the cut that flags {cut} of the humans"
                count = {"human": [humans[name] for name in on]}
                found |= Report.columns(on, AUROC, value)
            else:
                title, count = lead.name(), {"rows": [total[name] for name in on]}
            shown.append((title, on, {**count, **found}))
        on = [name for name in names if not humans[name]]
        found = Report.columns(on, FLAGGED, value)
        if found:
            title = f"{FLAGGED}, sets without humans: the AI its own verdict flags"
            shown.append((title, on, {"rows": [total[name] for name in on], **found}))
        on = [name for name in names if (name, FLAGGED, "human") in value]
        if on:
            title = f"{FLAGGED}, humans: the humans its own verdict flags"
            flagged = [value[name, FLAGGED, "human"] for name in on]
            shown.append((title, on, {"human": [humans[name] for name in on], FLAGGED: flagged}))
        tables = []
        for title, on, columns in shown:
            labels = [f"{name}{STALE}" if name in stale else name for name in on]
            tables.append(
                Table(
                    pl.DataFrame({"eval set": labels, **columns}),
                    title,
                    note=FOOTNOTE if stale.intersection(on) else "",
                    keys=[f"{self.catalog.task(name)[0].meta().name}/{name}" for name in on],
                )
            )
        return tables

    def board(
        self,
        results: pl.DataFrame,
        name: str,
        descs: Mapping[tuple[str, str], Desc] | None = None,
    ) -> Table:
        """A task's results, a row per variant under its name in `descs`, then its size: the
        metrics the task reports, in its order, a column per scope that has a value, named
        `<metric> <scope>` unless the scope is `all`; `±` is the error of the first. A task
        with one AI class has no column of that class next to a metric's `all`. Ranked by the
        first, the best on top."""
        cells = results.filter(task=name)
        variants = sorted(set(cells.select("detector", "variant").iter_rows()))
        keys = [f"{detector}/{variant}" for detector, variant in variants]
        stale = set(cells.filter("stale").select("detector", "variant").iter_rows())
        value, error = {}, {}
        for *variant, metric, scope, cell, spread in cells.select(
            "detector", "variant", "metric", "scope", "value", "error"
        ).iter_rows():
            value["/".join(variant), metric, scope] = cell
            error["/".join(variant), metric, scope] = spread
        ai = [cls for cls in self.counts(name) if cls != "human"]
        shown: dict[str, list[float | None]] = {}
        for metric in [reported.name() for reported in self.catalog.task(name)[1].reported()]:
            found = Report.columns(keys, metric, value)
            for scope, column in found.items():
                if [scope] == ai and metric in found:
                    continue  # the task's only AI class: the same rows as `all`
                first = not shown
                shown[scope if scope == metric else f"{metric} {scope}"] = column
                spreads = Report.columns(keys, metric, error).get(scope)
                if first and spreads:
                    shown["±"] = spreads
        labels, sizes = [], []
        for variant in variants:
            desc = (descs or {}).get(variant)
            label = desc.name if desc and desc.name else " ".join(variant)
            labels.append(f"{label}{STALE}" if variant in stale else label)
            sizes.append(desc.size if desc else None)
        frame = pl.DataFrame(
            {"key": keys, "detector": labels, "size": pl.Series(sizes, dtype=pl.String), **shown}
        )
        ranks = next(iter(shown), None)
        if ranks is not None:
            frame = frame.sort(
                ranks, descending=ranks not in LOWER, nulls_last=True, maintain_order=True
            )
        return Table(
            frame.drop("key"),
            name,
            note=FOOTNOTE if stale else "",
            keys=frame["key"].to_list(),
        )

    @staticmethod
    def columns(
        names: list[str], metric: str, value: dict[tuple[str, str, str], float]
    ) -> dict[str, list[float | None]]:
        """A metric's values on tasks, a column per scope that has any: named by the scope, or by
        the metric when it is `all`."""
        found = {}
        for scope in SCOPE.categories:
            cells = [value.get((name, metric, scope)) for name in names]
            if any(cell is not None for cell in cells):
                found[metric if scope == "all" else scope] = cells
        return found
