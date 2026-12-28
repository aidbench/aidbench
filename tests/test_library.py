"""The library end to end, as a project with its own detector, data and tasks wires it."""

import io
from pathlib import Path

import polars as pl
import pytest
import torch
from fakes.oracle import Right
from fakes.toy import Toy
from polars.testing import assert_frame_equal

from aidbench import (
    Catalog,
    Desc,
    Detector,
    Leaderboard,
    Local,
    Markdown,
    Metric,
    Report,
    Runner,
    Task,
)
from aidbench.metric import NONE
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr

MINE = pl.DataFrame(
    {
        "sample_id": ["mine:0", "mine:1", "mine:2", "mine:3"],
        "text": ["human 0.0", "human 0.0", "edited 0.5", "generated 1.0"],
        "cls": ["human", "human", "edited", "generated"],
    }
)
PLAIN = ~pl.col("text").str.starts_with("edited")  # the toy rows no one edited
TASKS = ["mine", "toy", "toy-plain"]


class Checkpoint(Detector[list[str]]):
    """A detector built from a run's name, with a column of its own."""

    def __init__(self, run: str) -> None:
        self.run = run
        self.scored = 0

    def name(self) -> str:
        return "mine"

    def desc(self) -> Desc:
        return Desc(variant=self.run, version=1, batch_size=3, mixed=True)

    def columns(self) -> pl.Schema:
        return pl.Schema({"length": pl.Int32})

    def load(self, device: torch.device) -> None:
        self.oracle = Right()

    def prepare(self, texts: list[str]) -> list[str]:
        return texts

    def predict(self, batch: list[str]) -> pl.DataFrame:
        self.scored += len(batch)
        return self.oracle.predict(batch).with_columns(length=pl.Series(batch).str.len_chars())


class Length(Metric, frozen=True):
    """The mean of a detector's own `length`; no value for a detector without it."""

    def name(self) -> str:
        return "length"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        if "length" not in rows.columns:
            return NONE
        return rows.select(scope=pl.lit("all"), n=pl.len(), value=pl.col("length").mean())


@pytest.fixture
def catalog() -> Catalog:
    catalog = Catalog([Toy()])
    mine = Task(
        name="mine",
        split="test",
        lead=TprAtFpr(fpr=0.01),
        metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
        leaderboard="fpr1",
    )
    catalog.add(Local("mine", {"test": MINE}, [mine]))
    plain = Task(
        name="toy-plain",
        split="test",
        lead=Auroc(),
        metrics=[Length()],
        leaderboard=None,
        where=PLAIN,
    )
    catalog.add_task("toy", plain)
    return catalog


def value(results: pl.DataFrame, task: str, metric: str, scope: str = "all") -> float:
    [found] = results.filter(task=task, metric=metric, scope=scope)["value"]
    return found


def test_own_detector_data_and_tasks(catalog: Catalog, tmp_path: Path) -> None:
    detector = Checkpoint("run-1")
    readouts = Runner(detector, catalog, tmp_path).run(TASKS)
    stamps = {(r.stamp.detector, r.stamp.variant, r.stamp.source) for r in readouts}
    assert stamps == {("mine", "run-1", "mine"), ("mine", "run-1", "toy")}
    assert detector.scored == len(MINE) + len(Toy().built("test"))

    results = Report(catalog).results(readouts, TASKS)
    assert set(results["task"]) == set(TASKS)
    assert value(results, "mine", "auroc") == pytest.approx(1.0)
    assert value(results, "mine", "flagged", "human") == pytest.approx(0.0)
    assert value(results, "toy-plain", "auroc") == pytest.approx(1.0)
    kept = Toy().built("test").filter(PLAIN)
    assert results.filter(task="toy-plain", metric="auroc")["n"].to_list() == [len(kept)]
    assert value(results, "toy-plain", "length") == pytest.approx(
        kept["text"].str.len_chars().mean()
    )


def test_a_second_run_reads_the_first(catalog: Catalog, tmp_path: Path) -> None:
    first = Runner(Checkpoint("run-1"), catalog, tmp_path).run(TASKS)
    again = Checkpoint("run-1")
    second = Runner(again, catalog, tmp_path).run(TASKS)
    assert again.scored == 0
    for one, other in zip(first, second, strict=True):
        assert one.stamp == other.stamp
        assert_frame_equal(one.frame, other.frame)
    other_run = Checkpoint("run-2")
    Runner(other_run, catalog, tmp_path).run(TASKS)
    assert other_run.scored > 0


def test_next_to_other_detectors(catalog: Catalog) -> None:
    """A new task on a split reads the readouts others already have for it."""
    readouts = Runner(Checkpoint("run-1"), catalog).run(TASKS)
    others = [
        found
        for detector in Detector.find("fakes.oracle", None)
        for found in Runner(detector, catalog).run(["toy"])
    ]
    report = Report(catalog)
    results = report.results([*others, *readouts], ["toy", "toy-plain"])
    board = results.filter(task="toy-plain", metric="auroc")
    assert set(board["variant"]) == {"run-1", "right", "human", "ai", "noverdict"}
    assert results.filter(detector="fakes.oracle", metric="length").is_empty()
    out = io.StringIO()
    Markdown(out).write(report.tables(results))
    assert "run-1" in out.getvalue()


def test_leaderboard_of_results_saved_apart(catalog: Catalog, tmp_path: Path) -> None:
    """Results evaluated at another time add up with a run's, and rank on the sets all have."""
    report = Report(catalog)
    oracles = [
        found
        for detector in Detector.find("fakes.oracle", None)
        for found in Runner(detector, catalog).run(["toy"])
    ]
    report.results(oracles, ["toy"]).write_parquet(tmp_path / "published.parquet")
    published = pl.read_parquet(tmp_path / "published.parquet")
    readouts = Runner(Checkpoint("run-1"), catalog).run(TASKS)

    everything = Leaderboard(pl.concat([published, report.results(readouts, TASKS)]))
    lead = dict(everything.frame.select("variant", "tpr@1%fpr").iter_rows())
    assert everything.sets["tpr@1%fpr"] == 2  # toy and mine
    assert lead["run-1"] == pytest.approx(1.0)
    assert lead["right"] is None  # the oracles have no readouts of mine

    shared = Leaderboard(pl.concat([published, report.results(readouts, ["toy"])]), least=1)
    assert set(shared.frame["variant"][:3]) == {"run-1", "right", "noverdict"}  # tied at the top
    assert dict(shared.frame.select("variant", "tpr@1%fpr generated").iter_rows()) == {
        "run-1": 1.0,
        "right": 1.0,
        "noverdict": 1.0,
        "human": 0.0,
        "ai": 0.0,
    }
    with (tmp_path / "leaderboard.md").open("w") as out:
        Markdown(out).write([shared.table()])
    assert "run-1" in (tmp_path / "leaderboard.md").read_text()


def test_task_off_the_leaderboard(catalog: Catalog) -> None:
    """A task without a place has its results, and no column of the leaderboard counts it."""
    off = Task(
        name="toy-off",
        split="test",
        lead=TprAtFpr(fpr=0.01),
        metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
        leaderboard=None,
    )
    catalog.add_task("toy", off)
    readouts = Runner(Checkpoint("run-1"), catalog).run(["toy", "toy-off"])
    results = Report(catalog).results(readouts, ["toy", "toy-off"])
    assert not results.filter(task="toy-off", metric="tpr@1%fpr").is_empty()
    assert Leaderboard(results).sets == Leaderboard(results.filter(task="toy")).sets
