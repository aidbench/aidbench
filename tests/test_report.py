import io

import polars as pl
import pytest
from rich.console import Console

from aidbench.catalog import Catalog
from aidbench.detector import Detector
from aidbench.report import TOP, Report
from aidbench.results import Readouts
from aidbench.task import RESULTS

VARIANTS = {"right", "human", "ai", "noverdict"}


def restamped(readouts: list[Readouts], **update: object) -> list[Readouts]:
    """The readouts as if their stamps said otherwise."""
    return [
        Readouts(stamp=found.stamp.model_copy(update=update), frame=found.frame)
        for found in readouts
    ]


def test_results(catalog: Catalog, results: pl.DataFrame) -> None:
    assert set(results.columns) == {"task", "detector", "variant", "stale", *RESULTS.names()}
    assert set(results["variant"]) == VARIANTS
    assert set(results["task"]) == {"toy", "toy-extra", "toy-edits", "toy-ai"}
    assert not results["stale"].any()
    for task in set(results["task"]):
        names = {metric.name() for metric in catalog.task(task)[1].reported()}
        assert set(results.filter(task=task)["metric"]) <= names


def test_tasks_limit_the_results(catalog: Catalog, readouts: list[Readouts]) -> None:
    results = Report(catalog).results(readouts, ["toy-ai"])
    assert set(results["task"]) == {"toy-ai"}


def test_no_readouts(catalog: Catalog) -> None:
    results = Report(catalog).results([], None)
    assert results.is_empty()
    assert {"task", "detector", "variant", "stale", "metric", "value"} <= set(results.columns)


def old(readouts: list[Readouts]) -> list[Readouts]:
    """The readouts as if an older version of their detectors had scored them."""
    return [
        Readouts(
            stamp=found.stamp.model_copy(update={"meta": found.stamp.meta | {"version": 0}}),
            frame=found.frame,
        )
        for found in readouts
    ]


def test_without_detectors_everything_counts(catalog: Catalog, readouts: list[Readouts]) -> None:
    """Readouts of a detector the code doesn't have, and of another version: shown, unflagged."""
    results = Report(catalog).results([*restamped(readouts, detector="gone"), *old(readouts)])
    assert set(results["detector"]) == {"gone", "fakes.oracle"}
    assert not results["stale"].any()


def test_another_version_is_flagged(catalog: Catalog, readouts: list[Readouts]) -> None:
    coded = Detector.find("fakes.oracle", None)
    assert not Report(catalog).results(readouts, None, coded)["stale"].any()
    results = Report(catalog).results(old(readouts), None, coded)
    assert set(results["variant"]) == VARIANTS
    assert results["stale"].all()


def test_unknown_variant_is_skipped(catalog: Catalog, readouts: list[Readouts]) -> None:
    coded = Detector.find("fakes.oracle", "right")
    results = Report(catalog).results(readouts, None, coded)
    assert set(results["variant"]) == {"right"}
    assert Report(catalog).results(readouts, None, []).is_empty()


@pytest.mark.parametrize("update", [{"revision": "abc"}, {"rows": 3}])
def test_readouts_of_other_data_are_skipped(
    catalog: Catalog, readouts: list[Readouts], update: dict
) -> None:
    results = Report(catalog).results(restamped(readouts, **update), None)
    assert results.is_empty()


def values(board: pl.DataFrame, key: str) -> list[dict]:
    """The cells of a board column that have a value."""
    return [cell for cell in board[key] if cell is not None and cell["value"] is not None]


def test_board_is_sorted_by_the_lead(catalog: Catalog, results: pl.DataFrame) -> None:
    report = Report(catalog)
    for task, cells in Report.tasks(results):
        heads, board = report.board(task, cells)
        lead = catalog.task(task)[1].lead
        metric, scope, key = heads[0]
        assert metric == lead.name()
        found = [cell["value"] for cell in values(board, key)]
        assert found == sorted(found, reverse=lead.higher(scope))
        assert len(board) == cells.select("detector", "variant").n_unique()


def test_board_top(catalog: Catalog, results: pl.DataFrame) -> None:
    """At most `TOP` cells of a column are top, none is worse than another, never the lead's."""
    report = Report(catalog)
    tops = 0
    for task, cells in Report.tasks(results):
        heads, board = report.board(task, cells)
        metrics = {metric.name(): metric for metric in catalog.task(task)[1].reported()}
        assert not any(cell["top"] for cell in values(board, heads[0][2]))
        for metric, scope, key in heads[1:]:
            sign = 1 if metrics[metric].higher(scope) else -1
            top = [sign * round(c["value"], 3) for c in values(board, key) if c["top"]]
            rest = [sign * round(c["value"], 3) for c in values(board, key) if not c["top"]]
            assert len(top) <= TOP
            assert not top or not rest or min(top) > max(rest)
            tops += len(top)
    assert tops > 0


def test_both_formats_render(catalog: Catalog, results: pl.DataFrame) -> None:
    report = Report(catalog)
    console = Console(file=io.StringIO(), width=200)
    report.show(results, console)
    assert isinstance(console.file, io.StringIO)
    for text in [console.file.getvalue(), report.markdown(results)]:
        for name in set(results["task"]) | set(results["variant"]) | set(results["metric"]):
            assert name in text
