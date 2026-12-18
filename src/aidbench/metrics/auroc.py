import polars as pl

from aidbench.metric import NONE, Metric


class Auroc(Metric, frozen=True):
    """The area under the ROC curve of all AI rows, edited and generated, against the humans:
    the chance an AI row outscores a human row, ties counting half."""

    def name(self) -> str:
        return "auroc"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        human = rows.filter(pl.col("cls") == "human")["score"].sort()
        if human.is_empty():
            return NONE
        ai = rows.filter(pl.col("cls") != "human")["score"]
        below = human.search_sorted(ai, "left")
        upto = human.search_sorted(ai, "right")
        wins = (below + upto) / (2 * len(human))  # humans under each AI row, ties half
        return pl.DataFrame({"scope": ["all"], "n": [len(rows)], "value": [wins.mean()]})
