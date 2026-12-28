"""The website's data: the leaderboard, each variant's report tables and each task's board, in
one JSON file."""

import re
from collections.abc import Mapping, Sequence
from importlib.metadata import version as package_version
from pathlib import Path

import polars as pl
from pydantic import BaseModel, SerializeAsAny

from aidbench.detector import Desc
from aidbench.format.formatter import Formatter
from aidbench.leaderboard import VARIANT, Leaderboard
from aidbench.report import Report
from aidbench.source import SourceMeta
from aidbench.table import Cell, Table
from aidbench.task import Task

FILE = "site.json"
# columns that stay a number: an AUROC, an F1, a correlation or a closeness is not a share of
# anything
SCORES = re.compile(r"auroc|f1(_\w+)?|spearman_\w+|1-gap")
SCORE, SHARE = 3, 4  # the places of a cell: the site tells a share from a score by them


class Sheet(BaseModel, frozen=True):
    """A `Table` as JSON, its cells text. A score is as `aidb` prints it; a share has four
    places, one more, and the site shows it as a percentage to two by moving its point."""

    title: str
    columns: list[str]
    rows: list[list[str]]  # the first cell names the row
    # what each row is of, the path of its page: `<detector>/<variant>` or `<source>/<task>`
    keys: list[str]
    footer: list[str]
    note: str

    @staticmethod
    def of(table: Table) -> Sheet:
        columns = table.frame.columns
        places = [SCORE if SCORES.fullmatch(name) else SHARE for name in columns]
        return Sheet(
            title=table.title,
            columns=columns,
            rows=[Sheet.text(row, places) for row in table.frame.rows()],
            keys=table.keys,
            footer=[Formatter.text(cell) for cell in table.footer],  # counts; may be empty
            note=table.note,
        )

    @staticmethod
    def text(cells: Sequence[Cell], places: Sequence[int]) -> list[str]:
        """The cells of a row, each to the places of its column."""
        return [Formatter.text(cell, to) for cell, to in zip(cells, places, strict=True)]


class Variant(BaseModel, frozen=True):
    """A detector variant: its description in the code and its report tables."""

    detector: str
    variant: str
    name: str  # as the leaderboard names its row
    # with the fields of its own class; None for a variant the code doesn't have
    desc: SerializeAsAny[Desc] | None
    tables: list[Sheet]


class EvalSet(BaseModel, frozen=True):
    """A task of a dataset: what its rows are and its board."""

    name: str
    split: str
    lead: str  # the metric that ranks its board
    leaderboard: str | None  # its place on the leaderboard; None: it counts in no column
    rows: dict[str, int]  # per class, the classes it has
    generators: int | None  # the models of its AI rows; None when the source names none
    board: Sheet

    @staticmethod
    def of(
        report: Report, results: pl.DataFrame, descs: Mapping[tuple[str, str], Desc], task: Task
    ) -> EvalSet:
        ai = report.rows(task.name).filter(pl.col("cls") != "human")
        models = ai.filter(pl.col("model") != "")["model"]  # a null is no model either
        return EvalSet(
            name=task.name,
            split=task.split,
            lead=task.lead.name(),
            leaderboard=task.leaderboard,
            rows=report.counts(task.name),
            generators=models.n_unique() if len(models) else None,
            board=Sheet.of(report.board(results, task.name, descs)),
        )


class Dataset(BaseModel, frozen=True):
    """A source and its tasks that have results."""

    meta: SourceMeta
    sets: list[EvalSet]


class Site(BaseModel, frozen=True):
    version: str  # of the package that wrote it
    origin: str  # where the results are from; empty for a local folder
    leaderboard: Sheet
    variants: list[Variant]
    datasets: list[Dataset]  # in the catalog's order

    @staticmethod
    def of(
        report: Report,
        results: pl.DataFrame,
        descs: Mapping[tuple[str, str], Desc],
        origin: str = "",
    ) -> Site:
        """The site of a `Report.results` frame and the descriptions of its variants in the
        code, by detector and variant."""
        board = Leaderboard(results, descs)
        variants = []
        for detector, variant, name in board.frame.select(*VARIANT, "name").iter_rows():
            tables = report.variant(results.filter(detector=detector, variant=variant))
            variants.append(
                Variant(
                    detector=detector,
                    variant=variant,
                    name=name,
                    desc=descs.get((detector, variant)),
                    tables=[Sheet.of(table) for table in tables],
                )
            )
        scored = set(results["task"])
        datasets = []
        for source in report.catalog.sources.values():
            sets = [
                EvalSet.of(report, results, descs, task)
                for owner, task in report.catalog.tasks.values()
                if owner is source and task.name in scored
            ]
            if sets:
                datasets.append(Dataset(meta=source.meta(), sets=sets))
        return Site(
            version=package_version("aidbench"),
            origin=origin,
            leaderboard=Sheet.of(board.table()),
            variants=variants,
            datasets=datasets,
        )

    def save(self, folder: Path) -> Path:
        """Writes `folder/site.json`; returns its path."""
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / FILE
        path.write_text(self.model_dump_json(indent=1) + "\n")
        return path
