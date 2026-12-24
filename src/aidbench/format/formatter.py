"""A formatter writes tables in one format to the place it was made with."""

from abc import ABC, abstractmethod

from aidbench.table import Cell, Table


class Formatter(ABC):
    @abstractmethod
    def write(self, tables: list[Table]) -> None:
        """Writes the tables in its format to the place it was made with."""

    @staticmethod
    def text(cell: Cell) -> str:
        """A table cell: a count with thousands, a value to three places, a dash for none."""
        if cell is None:
            return "—"
        if isinstance(cell, float):
            return f"{cell:.3f}"
        return f"{cell:,}" if isinstance(cell, int) else cell
