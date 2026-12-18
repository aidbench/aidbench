"""The results of submissions on their tasks, as one frame and as a markdown table per task."""

import polars as pl

from aidbench.catalog import Catalog
from aidbench.submission import Submission
from aidbench.task import RESULTS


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

    @staticmethod
    def markdown(results: pl.DataFrame) -> str:
        """A table per task: a line per detector version, a column per group and metric."""
        sections = []
        by_task = results.partition_by("task", as_dict=True, maintain_order=True)
        for (task,), cells in by_task.items():
            wide = cells.select(
                row=pl.col("detector") + " " + pl.col("version"),
                column=pl.col("group") + " " + pl.col("metric"),
                value="value",
            ).pivot(on="column", index="row", values="value")
            lines = [["detector", *wide.columns[1:]], ["---"] * wide.width]
            for label, *values in wide.rows():
                lines.append([label, *["" if v is None else f"{v:.3f}" for v in values]])
            table = "\n".join(f"| {' | '.join(line)} |" for line in lines)
            sections.append(f"## {task}\n\n{table}")
        return "\n\n".join(sections)
