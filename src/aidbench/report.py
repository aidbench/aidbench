"""The results of detector variants on tasks: one frame, shown as a table per task."""

import json
import logging

import polars as pl
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from aidbench.catalog import Catalog
from aidbench.detector import Detector, DetectorMeta
from aidbench.results import Readouts
from aidbench.task import RESULTS, SCOPE

MISSING = "—"
ALL = "all"
TOP = 3  # cells in bold per column
STALE = "†"  # marks a variant scored by another version than the code's
FOOTNOTE = f"{STALE} scored by another version of the detector than the code's; rerun it"
log = logging.getLogger(__name__)


class Report:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog

    def results(
        self,
        readouts: list[Readouts],
        tasks: list[str] | None = None,
        detectors: list[Detector] | None = None,
    ) -> pl.DataFrame:
        """`task`, `detector`, `variant`, `stale` and `RESULTS`, a row per metric and scope: of
        `tasks`, or of every task with readouts when None. `detectors` are the code's: readouts
        of a variant not among them are skipped, those of another version are `stale`."""
        names = tasks or list(self.catalog.tasks)
        current = None
        if detectors is not None:
            current = {(d.name(), d.meta().variant): d.meta().version for d in detectors}
        on: dict[tuple[str, str], list[str]] = {}  # the tasks on each split
        for name in names:
            source, task = self.catalog.task(name)
            on.setdefault((source.meta().name, task.split), []).append(name)
        runs: dict[tuple[str, str], dict[tuple[str, str], Readouts]] = {}
        for found in readouts:
            s = found.stamp
            runs.setdefault((s.detector, s.variant), {})[(s.source, s.split)] = found
        counts: dict[tuple[str, str], int] = {}  # the rows of each split, loaded once
        rows: dict[str, pl.DataFrame] = {}  # those of each task, without their text
        parts = []
        for (detector, variant), splits in runs.items():
            label = f"{detector} {variant}"
            if current is not None and (detector, variant) not in current:
                log.warning(f"{label}: no such detector variant in the code; skipped")
                continue
            versions = {json.dumps(r.stamp.version) for r in splits.values()}
            if len(versions) > 1:
                log.warning(f"{label}: splits scored by {len(versions)} versions, rerun them")
            for name in names:
                source, task = self.catalog.task(name)
                key = (source.meta().name, task.split)
                if key not in splits:
                    continue
                if key not in counts:
                    split = source.load(task.split)
                    counts[key] = len(split)
                    rows |= {other: self.catalog.task(other)[1].rows(split) for other in on[key]}
                stamp, snapshot = splits[key].stamp, source.meta().snapshot
                revision = snapshot.revision if snapshot else None
                fresh = stamp.model_copy(update={"revision": revision, "rows": counts[key]})
                reason = stamp.stale(fresh)
                if reason is not None:
                    if name == on[key][0]:  # once per split, not per task on it
                        log.warning(f"{label} {'/'.join(key)}: {reason}; skipped, rerun it")
                    continue
                meta = DetectorMeta.model_validate(stamp.meta)
                results = task.evaluate(rows[name], splits[key].frame, meta)
                labels = {"task": name, "detector": detector, "variant": variant}
                old = current is not None and stamp.version != current[detector, variant]
                parts.append(
                    results.select(
                        *[pl.lit(v).alias(k) for k, v in labels.items()],
                        pl.lit(old).alias("stale"),
                        *RESULTS,
                    )
                )
        schema = pl.Schema(
            {"task": pl.String, "detector": pl.String, "variant": pl.String, "stale": pl.Boolean}
        )
        return pl.concat(parts) if parts else pl.DataFrame(schema=schema | RESULTS)

    def markdown(self, results: pl.DataFrame) -> str:
        """A section per task: its title and its board, the top cells in bold."""
        sections = []
        for task, cells in Report.tasks(results):
            heads, board = self.board(task, cells)
            lines = [
                ["detector", "variant", *[key for _, _, key in heads]],
                ["---", "---", *["---:"] * len(heads)],
            ]
            for detector, variant, stale, *row in board.rows():
                texts = [Report.cell(c) for c in row]
                marked = [f"**{t}**" if top else t for t, top in texts]
                lines.append([detector, Report.variant(variant, stale), *marked])
            table = "\n".join(f"| {' | '.join(line)} |" for line in lines)
            note = f"\n\n{FOOTNOTE}" if board["stale"].any() else ""
            sections.append(f"## {task}\n\n{self.title(task, cells)}\n\n{table}{note}")
        return "\n\n".join(sections)

    def show(self, results: pl.DataFrame, console: Console) -> None:
        """A terminal table per task, its board with the metric named over its first scope
        and the top cells in bold."""
        for task, cells in Report.tasks(results):
            heads, board = self.board(task, cells)
            table = Table(box=box.SIMPLE_HEAD, pad_edge=False, collapse_padding=True)
            table.add_column("detector", no_wrap=True)
            table.add_column("variant", no_wrap=True)
            previous = None
            for metric, scope, _ in heads:
                label = Text(f"{'' if metric == previous else metric}\n{scope.replace(ALL, '')}")
                table.add_column(label, justify="right", no_wrap=True)
                previous = metric
            for detector, variant, stale, *row in board.rows():
                texts = [Report.cell(c) for c in row]
                styled = [Text(t, style="bold" if top else "") for t, top in texts]
                table.add_row(detector, Report.variant(variant, stale), *styled)
            console.print(Text(self.title(task, cells), style="bold"))
            console.print(table)
            if board["stale"].any():
                console.print(FOOTNOTE)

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

    def board(
        self, task: str, cells: pl.DataFrame
    ) -> tuple[list[tuple[str, str, str]], pl.DataFrame]:
        """A task's results as `detector`, `variant` and a `{value, top}` per metric and scope,
        sorted by the lead; the (metric, scope, key) of those columns, in the task's order.
        `top`: among the best `TOP` of its column, never in the lead's."""
        found = self.catalog.task(task)[1]
        metrics = {metric.name(): metric for metric in found.reported()}
        lead = found.lead.name()
        scopes = SCOPE.categories.to_list()
        pairs = sorted(
            cells.select("metric", "scope").unique().iter_rows(),
            key=lambda pair: (list(metrics).index(pair[0]), scopes.index(pair[1])),
        )
        heads = [(m, s, m if s == ALL else f"{m}: {s}") for m, s in pairs]
        signs = pl.DataFrame(
            [(m, s, k, 1 if metrics[m].higher(s) else -1) for m, s, k in heads],
            schema={"metric": pl.String, "scope": SCOPE, "key": pl.String, "sign": pl.Int8},
            orient="row",
        )
        best = (pl.col("value").round(3) * pl.col("sign")).rank("max", descending=True)
        board = (
            cells.join(signs, on=["metric", "scope"])
            .with_columns(
                cell=pl.struct("value", top=(best.over("key") <= TOP) & (pl.col("metric") != lead))
            )
            .pivot(
                on="key", index=["detector", "variant", "stale"], values="cell", maintain_order=True
            )
            .select("detector", "variant", "stale", *[key for _, _, key in heads])
        )
        for metric, scope, key in heads:
            if metric == lead:  # the lead has one scope
                board = board.sort(
                    pl.col(key).struct.field("value"),
                    descending=metrics[lead].higher(scope),
                    nulls_last=True,
                )
        return heads, board

    @staticmethod
    def variant(variant: str, stale: bool) -> str:
        return f"{variant}{STALE}" if stale else variant

    @staticmethod
    def cell(cell: dict | None) -> tuple[str, bool]:
        """A board cell's text, and whether it is in its column's top."""
        if cell is None:
            return MISSING, False
        return f"{cell['value']:.3f}", cell["top"]
