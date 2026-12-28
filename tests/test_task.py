import polars as pl
import pytest
from fakes.oracle import VERDICTS, Right
from fakes.toy import Toy

from aidbench.detector import READOUTS
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.task import RESULTS, Task

COMMON = Right().metadata()
BINARY = COMMON.model_copy(update={"mixed": False})


@pytest.fixture(scope="module")
def split() -> pl.DataFrame:
    return Toy().built("test")


@pytest.fixture(scope="module")
def rows(split: pl.DataFrame) -> pl.DataFrame:
    """The split as a task on all of it reads it."""
    return task(lead=Auroc()).rows(split)


@pytest.fixture(scope="module")
def readouts(split: pl.DataFrame) -> pl.DataFrame:
    """The right answer for every row."""
    return split.select(
        "sample_id",
        score="distance",
        verdict=pl.col("cls").cast(pl.String).replace_strict(VERDICTS),
        amount="distance",
    ).cast({"sample_id": pl.String, **READOUTS})


def task(**fields: object) -> Task:
    plain = {"name": "t", "split": "test", "metrics": [], "leaderboard": None}
    return Task.model_validate(plain | fields)


def test_results_in_the_task_order(rows: pl.DataFrame, readouts: pl.DataFrame) -> None:
    found = task(lead=Auroc(), metrics=[MacroF1(), Flagged()])
    results = found.evaluate(rows, readouts, COMMON)
    assert results.schema == RESULTS
    assert list(dict.fromkeys(results["metric"])) == ["auroc", "f1", "flagged"]
    assert results.filter(metric="auroc")["value"].to_list() == [1.0]


def test_rows_drop_the_text(split: pl.DataFrame) -> None:
    rows = task(lead=Auroc()).rows(split)
    assert rows.columns == [column for column in split.columns if column != "text"]
    assert rows["sample_id"].to_list() == split["sample_id"].to_list()


@pytest.mark.parametrize(
    ("where", "kept"),
    [
        (pl.col("cls") == "generated", 1),
        (pl.col("text").str.starts_with("edited"), 2),  # the text is still there for `where`
        (pl.col("text").str.len_chars() > 1000, 0),
    ],
)
def test_where_keeps_its_rows(split: pl.DataFrame, where: pl.Expr, kept: int) -> None:
    rows = task(lead=Auroc(), where=where).rows(split)
    assert len(rows) == kept
    assert "text" not in rows.columns


def test_results_of_the_kept_rows(split: pl.DataFrame, readouts: pl.DataFrame) -> None:
    found = task(lead=Flagged(), where=pl.col("cls") == "generated")
    results = found.evaluate(found.rows(split), readouts, COMMON)
    assert results["scope"].to_list() == ["generated"]
    assert results["n"].to_list() == [1]


def test_metric_that_does_not_apply(rows: pl.DataFrame, readouts: pl.DataFrame) -> None:
    found = task(lead=Auroc(), metrics=[MacroF1()])
    assert "f1" in found.evaluate(rows, readouts, COMMON)["metric"]
    assert "f1" not in found.evaluate(rows, readouts, BINARY)["metric"]


def test_row_without_a_readout(rows: pl.DataFrame, readouts: pl.DataFrame) -> None:
    with pytest.raises(ValueError):
        task(lead=Auroc()).evaluate(rows, readouts.head(3), COMMON)


def test_readouts_of_other_rows_are_ignored(split: pl.DataFrame, readouts: pl.DataFrame) -> None:
    found = task(lead=Flagged(), where=pl.col("cls") == "generated")
    rows = found.rows(split)
    kept = readouts.join(rows, on="sample_id", how="semi")
    assert found.evaluate(rows, kept, COMMON).equals(found.evaluate(rows, readouts, COMMON))


def test_readout_column_of_the_rows(rows: pl.DataFrame, readouts: pl.DataFrame) -> None:
    """A readout column named like a column of the rows is no one's to read."""
    with pytest.raises(ValueError):
        task(lead=Auroc()).evaluate(rows, readouts.with_columns(domain=pl.lit("x")), COMMON)


def test_place_without_its_metrics() -> None:
    """A task on the leaderboard reports what its place counts, or it is no task."""
    with pytest.raises(ValueError, match="tpr@5%fpr"):
        task(lead=TprAtFpr(fpr=0.01), metrics=[Auroc(), Flagged()], leaderboard="fpr1")
