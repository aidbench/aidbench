"""Tables printed to a rich console."""

from rich import box
from rich.console import Console
from rich.table import Table as Grid
from rich.text import Text

from aidbench.format.formatter import Formatter
from aidbench.table import Table


class Terminal(Formatter):
    def __init__(self, console: Console) -> None:
        self.console = console

    def write(self, tables: list[Table]) -> None:
        for table in tables:
            names = table.frame.columns
            footer = [self.text(cell) for cell in table.footer] or [""] * len(names)
            grid = Grid(
                box=box.SIMPLE, pad_edge=False, collapse_padding=True, show_footer=any(footer)
            )
            grid.add_column(names[0], footer[0], no_wrap=True)
            for name, foot in zip(names[1:], footer[1:], strict=True):  # a word of it per line
                grid.add_column(name.replace(" ", "\n"), foot, justify="right", no_wrap=True)
            for row in table.frame.rows():
                grid.add_row(*[self.text(cell) for cell in row])
            if table.title:
                self.console.print(Text(table.title, style="bold"))
            # as wide as its cells need, even past the console: a narrow one wraps, cuts nothing
            wide = self.console.options.update(max_width=10_000)
            grid.width = self.console.measure(grid, options=wide).maximum
            self.console.print(grid, crop=False)
            if table.note:
                self.console.print(Text(table.note), end="\n\n")
