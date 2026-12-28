from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from aidbench.catalog import Catalog
from aidbench.errors import AidbError
from aidbench.local import Local
from aidbench.metrics.auroc import Auroc
from aidbench.schema import Schema
from aidbench.task import Task

ROWS = pl.DataFrame(
    {
        "sample_id": ["mine:0", "mine:1", "mine:2"],
        "text": ["a note", "a reply", "a draft"],
        "cls": ["human", "generated", "edited"],
        "team": ["a", "b", "a"],
    }
)
TASK = Task(name="mine", split="test", lead=Auroc(), metrics=[], leaderboard=None)


def test_from_a_frame() -> None:
    local = Local("mine", {"test": ROWS, "extra": ROWS.head(1)}, [TASK])
    rows = local.load("test")
    assert rows.schema == Schema.of(pl.Schema({"team": pl.String}))
    assert rows.select(ROWS.columns).equals(ROWS.cast({"cls": Schema.CLASS}))
    assert len(local.load("extra")) == 1
    assert (local.meta().name, local.meta().splits) == ("mine", ["test", "extra"])
    assert local.meta().snapshot is None


def test_from_a_parquet_file(tmp_path: Path) -> None:
    path = tmp_path / "rows.parquet"
    ROWS.write_parquet(path)
    assert_frame_equal(
        Local("mine", {"test": path}, [TASK]).load("test"),
        Local("mine", {"test": ROWS}, [TASK]).load("test"),
    )


def test_in_a_catalog() -> None:
    local = Local("mine", {"test": ROWS}, [TASK])
    assert Catalog([local]).task("mine") == (local, TASK)


@pytest.mark.parametrize("column", ["sample_id", "text", "cls"])
def test_required_columns(column: str) -> None:
    """Nothing is made up for a missing column, an id from the row order least of all."""
    with pytest.raises(ValueError):
        Local("mine", {"test": ROWS.drop(column)}, [TASK]).load("test")


def test_unknown_split() -> None:
    with pytest.raises(AidbError):
        Local("mine", {"test": ROWS}, [TASK]).load("nope")


def test_task_on_a_split_it_does_not_have() -> None:
    with pytest.raises(AidbError):
        Catalog([Local("mine", {"extra": ROWS}, [TASK])])
