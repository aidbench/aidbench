"""The results of submissions on their tasks: one frame, shown as a table per task."""

import polars as pl
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from aidbench.catalog import Catalog
from aidbench.submission import Submission
from aidbench.task import RESULTS

MISSING = "—"


class Report:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog

    def results(self, submissions: list[Submission]) -> pl.DataFrame:
        """`task`, `detector`, `version` and `RESULTS`, a row per group and metric."""
        rows: dict[tuple[str, str, str | None], pl.DataFrame] = {}  # each split loaded once
        parts = []
        for submission in submissions:
            for name in submission.tasks:
                source, task = self.catalog.task(name)
                split = f"{source.meta().name}/{task.split}"
                revision = submission.splits[split]
                key = (source.meta().name, task.split, revision)
                if key not in rows:
                    rows[key] = source.load(task.split, revision).drop("text")
                results = task.evaluate(rows[key], submission.readouts[split])
                labels = {
                    "task": name,
                    "detector": submission.detector,
                    "version": submission.version,
                }
                parts.append(
                    results.select(*[pl.lit(v).alias(k) for k, v in labels.items()], *RESULTS)
                )
        return pl.concat(parts) if parts else pl.DataFrame()

    def markdown(self, results: pl.DataFrame) -> str:
        """A section per task: its table, a header per detector version and metric, and the
        metrics' legend."""
        sections = []
        for task, cells in Report.tasks(results):
            heads, wide = self.wide(task, cells)
            lines = [
                ["group", "rows", *[f"{run}: {metric}" for run, metric in heads]],
                ["---", *["---:"] * (wide.width - 1)],
            ]
            for group, rows, *values in wide.rows():
                lines.append([group, f"{rows:,}", *[Report.cell(v) for v in values]])
            table = "\n".join(f"| {' | '.join(line)} |" for line in lines)
            legend = "\n".join(f"- {name}: {text}" for name, text in self.legend(task))
            sections.append(f"## {task}\n\n{self.title(task)}\n\n{table}\n\n{legend}")
        return "\n\n".join(sections)

    def show(self, results: pl.DataFrame, console: Console) -> None:
        """A terminal table per task, a column per detector version and metric, and the
        metrics' legend under it."""
        for task, cells in Report.tasks(results):
            heads, wide = self.wide(task, cells)
            table = Table(box=box.SIMPLE_HEAD)
            table.add_column("group", no_wrap=True)
            table.add_column("rows", justify="right", no_wrap=True)
            previous = None
            for run, metric in heads:  # a narrow terminal folds the headers, never the numbers
                label = Text(f"{'' if run == previous else run}\n{metric}")
                table.add_column(label, justify="right", overflow="fold")
                previous = run
            for group, rows, *values in wide.rows():
                table.add_row(Text(group), f"{rows:,}", *[Report.cell(v) for v in values])
            console.print(Text(self.title(task), style="bold"))
            console.print(table)
            for name, text in self.legend(task):
                console.print(Text(f"{name}: {text}", style="dim"))
            console.print()

    def title(self, task: str) -> str:
        source, found = self.catalog.task(task)
        meta = source.meta()
        return f"{task} ({meta.name}/{found.split}): {meta.description}"

    def legend(self, task: str) -> list[tuple[str, str]]:
        _, found = self.catalog.task(task)
        return [(metric.name(), metric.describe()) for metric in found.metrics]

    @staticmethod
    def tasks(results: pl.DataFrame) -> list[tuple[str, pl.DataFrame]]:
        by_task = results.partition_by("task", as_dict=True, maintain_order=True)
        return [(task, cells) for (task,), cells in by_task.items()]

    def wide(self, task: str, cells: pl.DataFrame) -> tuple[list[tuple[str, str]], pl.DataFrame]:
        """A task's results as `group`, `rows` (its count) and a column per detector version
        and metric, the metrics in the task's order; those columns' (detector version, metric)."""
        order = [name for name, _ in self.legend(task)]
        cells = cells.with_columns(
            run=pl.col("detector") + " " + pl.col("version"),
            column=pl.format("{} {}: {}", "detector", "version", "metric"),
            rank=pl.col("metric").replace_strict(order, range(len(order))),
        )
        runs = cells["run"].unique(maintain_order=True)
        heads = (
            cells.select("run", "metric", "column", "rank")
            .unique()
            .sort(pl.col("run").replace_strict(runs, range(len(runs))), "rank")
        )
        groups = cells.group_by("group", maintain_order=True).agg(rows=pl.col("n").max())
        values = cells.pivot(on="column", index="group", values="value")
        wide = groups.join(values, on="group", how="left", maintain_order="left")
        columns = wide.select("group", "rows", *heads["column"])
        return list(heads.select("run", "metric").iter_rows()), columns

    @staticmethod
    def cell(value: float | None) -> str:
        return MISSING if value is None else f"{value:.3f}"
