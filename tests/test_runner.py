from pathlib import Path

import polars as pl
import pytest
from fakes.counting import Counting
from fakes.oracle import COMMON, Right
from fakes.toy import ROWS
from polars.testing import assert_frame_equal

from aidbench.catalog import Catalog
from aidbench.detector import READOUTS, Detector, DetectorMeta
from aidbench.results import Readouts
from aidbench.runner import Runner


def run(
    detector: Detector,
    catalog: Catalog,
    results: Path | None,
    tasks: tuple[str, ...] = ("toy-extra",),
    rescore: bool = False,
) -> list[Readouts]:
    return Runner(detector, catalog, results, rescore).run(list(tasks))


def test_readouts_follow_the_rows(catalog: Catalog, tmp_path: Path) -> None:
    [found] = run(Counting(), catalog, tmp_path)
    rows = catalog.source("toy").load("extra")
    assert found.frame.schema == pl.Schema({"sample_id": pl.String, **READOUTS})
    assert found.frame["sample_id"].to_list() == rows["sample_id"].to_list()
    assert found.frame["score"].to_list() == rows["distance"].to_list()
    assert (found.stamp.source, found.stamp.split, found.stamp.rows) == ("toy", "extra", len(ROWS))


def test_a_split_is_scored_once(catalog: Catalog, tmp_path: Path) -> None:
    """Three tasks on one split and one on another: two readouts, the model loaded once."""
    detector = Counting()
    found = run(detector, catalog, tmp_path, ("toy", "toy-edits", "toy-ai", "toy-extra"))
    assert sorted(r.stamp.split for r in found) == ["extra", "test"]
    assert (detector.loads, detector.scored) == (1, 2 * len(ROWS))


@pytest.mark.parametrize("batch_size", [1, 3, len(ROWS), 100])
def test_any_batch_size_gives_the_same(catalog: Catalog, tmp_path: Path, batch_size: int) -> None:
    [by_two] = run(Counting(), catalog, tmp_path / "two")
    [found] = run(Counting(batch_size=batch_size), catalog, tmp_path / "other")
    assert_frame_equal(found.frame, by_two.frame)


def test_no_loader_processes_give_the_same(catalog: Catalog, tmp_path: Path) -> None:
    [ahead] = run(Counting(), catalog, tmp_path / "ahead")
    [found] = Runner(Counting(), catalog, tmp_path / "inline", workers=0).run(["toy-extra"])
    assert_frame_equal(found.frame, ahead.frame)


def test_saved_readouts_read_back(catalog: Catalog, tmp_path: Path) -> None:
    [found] = run(Counting(), catalog, tmp_path)
    [stored] = Readouts.scan(tmp_path)
    assert stored.stamp == found.stamp
    assert_frame_equal(stored.frame, found.frame)


def test_current_readouts_are_reused(catalog: Catalog, tmp_path: Path) -> None:
    [first] = run(Counting(), catalog, tmp_path)
    again = Counting()
    [second] = run(again, catalog, tmp_path)
    assert (again.loads, again.scored) == (0, 0)
    assert second.stamp == first.stamp
    assert_frame_equal(second.frame, first.frame)


def test_rescore(catalog: Catalog, tmp_path: Path) -> None:
    run(Counting(), catalog, tmp_path)
    again = Counting()
    run(again, catalog, tmp_path, rescore=True)
    assert again.scored == len(ROWS)


def test_new_version_scores_again(catalog: Catalog, tmp_path: Path) -> None:
    run(Counting(version=1), catalog, tmp_path)
    again = Counting(version=2)
    [found] = run(again, catalog, tmp_path)
    assert again.scored == len(ROWS)
    assert [stored.stamp for stored in Readouts.scan(tmp_path)] == [found.stamp]


def test_other_meta_changes_keep_the_readouts(catalog: Catalog, tmp_path: Path) -> None:
    """Only the version says the readouts changed."""
    run(Counting(batch_size=2), catalog, tmp_path)
    again = Counting(batch_size=3)
    run(again, catalog, tmp_path)
    assert again.scored == 0


@pytest.mark.parametrize("update", [{"revision": "abc"}, {"rows": 3}])
def test_other_data_scores_again(catalog: Catalog, tmp_path: Path, update: dict) -> None:
    """Readouts stamped with another data revision or row count are not the split's."""
    [first] = run(Counting(), catalog, tmp_path)
    Readouts(stamp=first.stamp.model_copy(update=update), frame=first.frame).save(tmp_path)
    again = Counting()
    [found] = run(again, catalog, tmp_path)
    assert again.scored == len(ROWS)
    assert found.stamp == first.stamp


def test_no_results_folder(
    catalog: Catalog, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scored every time, nothing written; the readouts are those a folder would hold."""
    monkeypatch.chdir(tmp_path)
    [stored] = run(Counting(), catalog, tmp_path / "results")
    detector = Counting()
    [first] = run(detector, catalog, None)
    [second] = run(detector, catalog, None)
    assert detector.scored == 2 * len(ROWS)
    assert first.stamp == second.stamp == stored.stamp
    assert_frame_equal(first.frame, stored.frame)
    assert [path.name for path in tmp_path.iterdir()] == ["results"]


class Pooled(Counting):
    """Keeps a column of its own next to the readouts."""

    def columns(self) -> pl.Schema:
        return pl.Schema({"pooled": pl.List(pl.Float32), "length": pl.Int32})

    def predict(self, batch: list[str]) -> pl.DataFrame:
        own = pl.DataFrame({"text": batch}).select(
            pooled=pl.concat_list(pl.col("text").str.len_chars(), pl.lit(1)),
            length=pl.col("text").str.len_chars(),
        )
        return pl.concat([super().predict(batch), own], how="horizontal")


def test_own_columns_are_kept(catalog: Catalog, tmp_path: Path) -> None:
    [found] = run(Pooled(), catalog, tmp_path)
    rows = catalog.source("toy").load("extra")
    own = Pooled().columns()
    assert found.frame.schema == pl.Schema({"sample_id": pl.String, **READOUTS, **own})
    assert found.frame["length"].to_list() == rows["text"].str.len_chars().to_list()
    [stored] = Readouts.scan(tmp_path)
    assert_frame_equal(stored.frame, found.frame)
    again = Pooled()
    [reused] = run(again, catalog, tmp_path)
    assert again.scored == 0
    assert_frame_equal(reused.frame, found.frame)


class Undelivered(Pooled):
    """Declares a column and doesn't give it."""

    def predict(self, batch: list[str]) -> pl.DataFrame:
        return super().predict(batch).drop("pooled")


@pytest.mark.parametrize("name", ["score", "amount", "sample_id"])
def test_own_column_of_a_taken_name(catalog: Catalog, name: str) -> None:
    class Taken(Right):
        def columns(self) -> pl.Schema:
            return pl.Schema({name: pl.Float32})

    with pytest.raises(ValueError):
        Runner(Taken(), catalog)


class Short(Right):
    def predict(self, batch: list[str]) -> pl.DataFrame:
        return super().predict(batch).head(len(batch) - 1)


class Unscored(Right):
    def predict(self, batch: list[str]) -> pl.DataFrame:
        return super().predict(batch).drop("score")


class Undeclared(Right):
    def predict(self, batch: list[str]) -> pl.DataFrame:
        return super().predict(batch).with_columns(extra=pl.lit(1.0))


class BinarySayingMixed(Right):
    def meta(self) -> DetectorMeta:
        return COMMON.model_copy(update={"mixed": False})


@pytest.mark.parametrize(
    "detector", [Short(), Unscored(), Undeclared(), Undelivered(), BinarySayingMixed()]
)
def test_wrong_answers(catalog: Catalog, tmp_path: Path, detector: Detector) -> None:
    with pytest.raises(ValueError):
        run(detector, catalog, tmp_path)
    assert not list(tmp_path.rglob("*.parquet"))
