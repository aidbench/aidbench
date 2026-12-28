"""The website's data: the leaderboard and each variant's report tables, in one JSON file."""

from collections.abc import Mapping, Sequence
from importlib.metadata import version as package_version
from pathlib import Path

import polars as pl
from pydantic import BaseModel, SerializeAsAny

from aidbench.detector import Desc
from aidbench.format.formatter import Formatter
from aidbench.leaderboard import VARIANT, Leaderboard
from aidbench.report import Report
from aidbench.table import Cell, Table

FILE = "site.json"


class Sheet(BaseModel, frozen=True):
    """A `Table` as JSON, its cells the text `aidb` prints: the site shows the same digits."""

    title: str
    columns: list[str]
    rows: list[list[str]]  # the first cell names the row
    footer: list[str]
    note: str

    @staticmethod
    def of(table: Table) -> Sheet:
        return Sheet(
            title=table.title,
            columns=table.frame.columns,
            rows=[Sheet.text(row) for row in table.frame.rows()],
            footer=Sheet.text(table.footer),
            note=table.note,
        )

    @staticmethod
    def text(cells: Sequence[Cell]) -> list[str]:
        return [Formatter.text(cell) for cell in cells]


class Page(BaseModel, frozen=True):
    """A detector variant: its description in the code and its report tables."""

    detector: str
    variant: str
    name: str  # as the leaderboard names its row
    stale: bool  # an eval set of it was scored by another version than the code's
    # with the fields of its own class; None for a variant the code doesn't have
    desc: SerializeAsAny[Desc] | None
    tables: list[Sheet]  # their titles without the variant


class Site(BaseModel, frozen=True):
    version: str  # of the package that wrote it
    origin: str  # where the results are from; empty for a local folder
    leaderboard: Sheet
    variants: list[Page]  # in the leaderboard's order: its row i is of variant i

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
        pages = []
        rows = board.frame.select(*VARIANT, "name", "stale").iter_rows()
        for detector, variant, name, stale in rows:
            label = f"{detector} {variant}, "  # how `Report.tables` starts a title
            tables = report.tables(results.filter(detector=detector, variant=variant))
            sheets = [
                Sheet.of(table).model_copy(update={"title": table.title.removeprefix(label)})
                for table in tables
            ]
            pages.append(
                Page(
                    detector=detector,
                    variant=variant,
                    name=name,
                    stale=stale,
                    desc=descs.get((detector, variant)),
                    tables=sheets,
                )
            )
        return Site(
            version=package_version("aidbench"),
            origin=origin,
            leaderboard=Sheet.of(board.table()),
            variants=pages,
        )

    def save(self, folder: Path) -> Path:
        """Writes `folder/site.json`; returns its path."""
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / FILE
        path.write_text(self.model_dump_json(indent=1) + "\n")
        return path
