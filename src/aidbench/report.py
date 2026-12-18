"""The results of detector variants on tasks: one frame, shown as a table per task."""

import json
import logging

import polars as pl
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from aidbench.catalog import Catalog
from aidbench.detector import DetectorMeta
from aidbench.results import Readouts
from aidbench.task import RESULTS

MISSING = "—"
ALL = "all"
log = logging.getLogger(__name__)


class Report:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog

    def results(self, readouts: list[Readouts], tasks: list[str] | None) -> pl.DataFrame:
        """`task`, `detector`, `variant` and `RESULTS`, a row per metric and scope: of `tasks`,
        or of every task with readouts when None."""
        runs: dict[tuple[str, str], dict[tuple[str, str], Readouts]] = {}
        for found in readouts:
            s = found.stamp
            runs.setdefault((s.detector, s.variant), {})[(s.source, s.split)] = found
        rows: dict[tuple[str, str], pl.DataFrame] = {}  # each split loaded once
        parts = []
        for (detector, variant), splits in runs.items():
            label = f"{detector} {variant}"
            metas = {json.dumps(r.stamp.meta, sort_keys=True) for r in splits.values()}
            if len(metas) > 1:
                log.warning(f"{label}: splits scored with {len(metas)} different metas, rerun them")
            stale = set()
            for name in tasks or list(self.catalog.tasks):
                source, task = self.catalog.task(name)
                key = (source.meta().name, task.split)
                if key not in splits or key in stale:
                    continue
                stamp, snapshot = splits[key].stamp, source.meta().snapshot
                revision = snapshot.revision if snapshot else None
                if stamp.revision != revision:
                    log.warning(
                        f"{label} {'/'.join(key)}: scored on data revision {stamp.revision}, the "
                        f"source pins {revision}; skipped, rerun it"
                    )
                    stale.add(key)
                    continue
                if key not in rows:
                    rows[key] = source.load(task.split).drop("text")
                if len(rows[key]) != stamp.rows:
                    log.warning(
                        f"{label} {'/'.join(key)}: scored on {stamp.rows:,} rows, the data has "
                        f"{len(rows[key]):,}; skipped, rerun it"
                    )
                    stale.add(key)
                    continue
                meta = DetectorMeta.model_validate(stamp.meta)
                results = task.evaluate(rows[key], splits[key].frame, meta)
                labels = {"task": name, "detector": detector, "variant": variant}
                parts.append(
                    results.select(*[pl.lit(v).alias(k) for k, v in labels.items()], *RESULTS)
                )
        schema = pl.Schema({"task": pl.String, "detector": pl.String, "variant": pl.String})
        return pl.concat(parts) if parts else pl.DataFrame(schema=schema | RESULTS)

    def markdown(self, results: pl.DataFrame) -> str:
        """A section per task: its title and its table, a row per detector variant and a
        column per metric and scope."""
        sections = []
        for task, cells in Report.tasks(results):
            heads, wide = self.wide(task, cells)
            lines = [
                ["detector", *[Report.column(metric, scope) for metric, scope in heads]],
                ["---", *["---:"] * len(heads)],
            ]
            for run, *values in wide.rows():
                lines.append([run, *[Report.cell(v) for v in values]])
            table = "\n".join(f"| {' | '.join(line)} |" for line in lines)
            sections.append(f"## {task}\n\n{self.title(task, cells)}\n\n{table}")
        return "\n\n".join(sections)

    def show(self, results: pl.DataFrame, console: Console) -> None:
        """A terminal table per task, a row per detector variant, a column per metric and
        scope with the metric named over its first scope."""
        for task, cells in Report.tasks(results):
            heads, wide = self.wide(task, cells)
            table = Table(box=box.SIMPLE_HEAD, pad_edge=False, collapse_padding=True)
            table.add_column("detector", no_wrap=True)
            previous = None
            for metric, scope in heads:  # a narrow terminal folds the headers, never the numbers
                label = Text(f"{'' if metric == previous else metric}\n{scope.replace(ALL, '')}")
                table.add_column(label, justify="right", overflow="fold")
                previous = metric
            for run, *values in wide.rows():
                table.add_row(Text(run), *[Report.cell(v) for v in values])
            console.print(Text(self.title(task, cells), style="bold"))
            console.print(table)

    def title(self, task: str, cells: pl.DataFrame) -> str:
        """The task, its split and its rows per class."""
        source, found = self.catalog.task(task)
        classes = cells.filter(pl.col("scope") != ALL).group_by("scope").agg(pl.col("n").max())
        counts = [f"{n:,} {scope}" for scope, n in classes.sort("scope").iter_rows()]
        rows = ", ".join(counts) or f"{cells['n'].max():,} rows"
        return f"{task} ({source.meta().name}/{found.split}, {rows})"

    @staticmethod
    def tasks(results: pl.DataFrame) -> list[tuple[str, pl.DataFrame]]:
        by_task = results.partition_by("task", as_dict=True, maintain_order=True)
        return [(task, cells) for (task,), cells in by_task.items()]

    def wide(self, task: str, cells: pl.DataFrame) -> tuple[list[tuple[str, str]], pl.DataFrame]:
        """A task's results as `run` (the detector variant) and a column per metric and scope,
        the metrics in the task's order; those columns' (metric, scope)."""
        order = [metric.name() for metric in self.catalog.task(task)[1].metrics]
        cells = cells.with_columns(
            run=pl.format("{} {}", "detector", "variant"),
            column=pl.when(pl.col("scope") == ALL)
            .then("metric")
            .otherwise(pl.format("{}: {}", "metric", "scope")),
            rank=pl.col("metric").replace_strict(order, range(len(order))),
        )
        heads = cells.select("metric", "scope", "column", "rank").unique().sort("rank", "scope")
        values = cells.pivot(on="column", index="run", values="value", maintain_order=True)
        wide = values.select("run", *heads["column"])
        return [(m, str(s)) for m, s in heads.select("metric", "scope").iter_rows()], wide

    @staticmethod
    def column(metric: str, scope: str) -> str:
        return metric if scope == ALL else f"{metric}: {scope}"

    @staticmethod
    def cell(value: float | None) -> str:
        return MISSING if value is None else f"{value:.3f}"
