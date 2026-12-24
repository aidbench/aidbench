"""The results of detector variants on tasks: one frame, shown as tables with a row per eval set."""

import json
import logging

import polars as pl
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from aidbench.catalog import Catalog
from aidbench.detector import Detector, DetectorMeta
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.results import Readouts
from aidbench.task import RESULTS, SCOPE

MISSING = "—"
SET = "eval set"  # the first column of every table
STALE = "†"  # marks an eval set scored by another version than the code's
FOOTNOTE = f"{STALE} scored by another version of the detector than the code's; rerun it"
AUROC, FLAGGED = Auroc().name(), Flagged().name()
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
        """`task`, `detector`, `variant`, `stale` and `RESULTS`, a row per metric and scope: of
        `tasks`, or of every task with readouts when None. `detectors` are the code's: readouts
        of a variant not among them are skipped, those of another version are `stale`."""
        current = None
        if detectors is not None:
            current = {(d.name(), d.meta().variant): d.meta().version for d in detectors}
        on: dict[tuple[str, str], list[str]] = {}  # the tasks on each split
        for name in tasks or list(self.catalog.tasks):
            source, task = self.catalog.task(name)
            on.setdefault((source.meta().name, task.split), []).append(name)
        latest = {
            (r.stamp.detector, r.stamp.variant, r.stamp.source, r.stamp.split): r for r in readouts
        }
        versions: dict[str, set[str]] = {}  # of each variant's readouts
        parts = []
        for found in latest.values():
            stamp, key = found.stamp, (found.stamp.source, found.stamp.split)
            label = f"{stamp.detector} {stamp.variant}"
            if current is not None and (stamp.detector, stamp.variant) not in current:
                if label not in versions:
                    log.warning(f"{label}: no such detector variant in the code; skipped")
                versions[label] = set()
                continue
            versions.setdefault(label, set()).add(json.dumps(stamp.version))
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
            meta = DetectorMeta.model_validate(stamp.meta)
            old = current is not None and stamp.version != current[stamp.detector, stamp.variant]
            for name, kept in rows.items():
                results = self.catalog.task(name)[1].evaluate(kept, found.frame, meta)
                labels = {"task": name, "detector": stamp.detector, "variant": stamp.variant}
                parts.append(
                    results.select(
                        *[pl.lit(v).alias(k) for k, v in labels.items()],
                        pl.lit(old).alias("stale"),
                        *RESULTS,
                    )
                )
        for label, found in versions.items():
            if len(found) > 1:
                log.warning(f"{label}: splits scored by {len(found)} versions, rerun them")
        schema = pl.Schema(
            {"task": pl.String, "detector": pl.String, "variant": pl.String, "stale": pl.Boolean}
        )
        return pl.concat(parts) if parts else pl.DataFrame(schema=schema | RESULTS)

    def tables(self, cells: pl.DataFrame) -> dict[str, pl.DataFrame]:
        """One variant's results as titled tables, a row per eval set in the catalog's order: a
        table per lead metric, tpr@fpr first, then the flag rates of the sets without humans and
        of every set's humans. A table without values is left out."""
        found = cells.select("task", "metric", "scope", "value").iter_rows()
        value = {(task, metric, scope): cell for task, metric, scope, cell in found}
        names = [name for name in self.catalog.tasks if name in set(cells["task"])]
        stale = set(cells.filter("stale")["task"])
        label = {name: f"{name}{STALE}" if name in stale else name for name in names}
        counts = {name: dict(self.rows(name)["cls"].value_counts().iter_rows()) for name in names}
        humans = {name: counts[name].get("human", 0) for name in names}
        total = {name: sum(counts[name].values()) for name in names}
        leads = {name: self.catalog.task(name)[1].lead for name in names}
        tables = {}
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
            tables[title] = pl.DataFrame({SET: [label[name] for name in on], **count, **found})
        on = [name for name in names if not humans[name]]
        found = Report.columns(on, FLAGGED, value)
        if found:
            title = f"{FLAGGED}, sets without humans: the AI its own verdict flags"
            sets = {SET: [label[name] for name in on], "rows": [total[name] for name in on]}
            tables[title] = pl.DataFrame({**sets, **found})
        on = [name for name in names if (name, FLAGGED, "human") in value]
        if on:
            tables[f"{FLAGGED}, humans: the humans its own verdict flags"] = pl.DataFrame(
                {
                    SET: [label[name] for name in on],
                    "human": [humans[name] for name in on],
                    FLAGGED: [value[name, FLAGGED, "human"] for name in on],
                }
            )
        return tables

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

    def show(self, results: pl.DataFrame, console: Console) -> None:
        """A heading per detector variant, then its tables for a terminal."""
        for heading, cells in Report.variants(results):
            console.print(Text(heading, style="bold"), end="\n\n")
            for title, frame in self.tables(cells).items():
                console.print(Text(title))
                console.print(Report.ascii(frame))
            if cells["stale"].any():
                console.print(FOOTNOTE)

    def markdown(self, results: pl.DataFrame) -> str:
        """A section per detector variant, a subsection per table."""
        sections = []
        for heading, cells in Report.variants(results):
            sections.append(f"## {heading}")
            for title, frame in self.tables(cells).items():
                sections.append(f"### {title}\n\n{Report.pipes(frame)}")
            if cells["stale"].any():
                sections.append(FOOTNOTE)
        return "\n\n".join(sections)

    @staticmethod
    def variants(results: pl.DataFrame) -> list[tuple[str, pl.DataFrame]]:
        """The results of each detector variant, under its name."""
        by = results.partition_by("detector", "variant", as_dict=True, maintain_order=True)
        return [(f"{detector} {variant}", cells) for (detector, variant), cells in by.items()]

    @staticmethod
    def ascii(frame: pl.DataFrame) -> Table:
        """A frame as a terminal table: its first column names the rows, the others are numbers."""
        table = Table(box=box.SIMPLE_HEAD, pad_edge=False, collapse_padding=True)
        table.add_column(frame.columns[0], no_wrap=True)
        for column in frame.columns[1:]:
            table.add_column(column, justify="right", no_wrap=True)
        for row in frame.rows():
            table.add_row(*[Report.text(cell) for cell in row])
        return table

    @staticmethod
    def pipes(frame: pl.DataFrame) -> str:
        """A frame as a markdown table."""
        lines = [frame.columns, ["---", *["---:"] * (frame.width - 1)]]
        lines += [[Report.text(cell) for cell in row] for row in frame.rows()]
        return "\n".join(f"| {' | '.join(line)} |" for line in lines)

    @staticmethod
    def text(cell: str | int | float | None) -> str:
        """A table cell: a count with thousands, a value to three places, a dash for none."""
        if cell is None:
            return MISSING
        if isinstance(cell, float):
            return f"{cell:.3f}"
        return f"{cell:,}" if isinstance(cell, int) else cell
