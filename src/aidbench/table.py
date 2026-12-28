"""A table to show: what a report or a leaderboard hands to a formatter."""

from dataclasses import dataclass, field

import polars as pl

type Cell = str | int | float | None


@dataclass
class Table:
    frame: pl.DataFrame  # the first column names the rows, the others are numbers, a null is none
    title: str = ""
    footer: list[Cell] = field(default_factory=list)  # a last row apart, a cell per column
    note: str = ""  # a line under the table
    # what each row is of, for a page to link it: `<detector>/<variant>` or `<source>/<task>`
    keys: list[str] = field(default_factory=list)
