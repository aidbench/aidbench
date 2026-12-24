"""Tables written as markdown to a text file."""

from collections.abc import Sequence
from typing import TextIO

from aidbench.format.formatter import Formatter
from aidbench.table import Cell, Table


class Markdown(Formatter):
    def __init__(self, out: TextIO) -> None:
        self.out = out

    def write(self, tables: list[Table]) -> None:
        for table in tables:
            frame = table.frame
            lines: list[Sequence[Cell]] = [frame.columns, ["---", *["---:"] * (frame.width - 1)]]
            lines += frame.rows()
            if table.footer:
                lines.append(table.footer)
            pipes = [f"| {' | '.join(self.text(cell) for cell in line)} |" for line in lines]
            parts = [f"### {table.title}" if table.title else "", "\n".join(pipes), table.note]
            self.out.write("\n\n".join(part for part in parts if part) + "\n\n")
