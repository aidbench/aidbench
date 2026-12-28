import io

import polars as pl
import pytest
from rich.console import Console

from aidbench.catalog import Catalog
from aidbench.detector import Detector
from aidbench.format.markdown import Markdown
from aidbench.format.terminal import Terminal
from aidbench.report import STALE, Report
from aidbench.results import Readouts

VARIANTS = {"right", "human", "ai", "noverdict"}


def restamped(readouts: list[Readouts], **update: object) -> list[Readouts]:
    """The readouts as if their stamps said otherwise."""
    return [
        Readouts(stamp=found.stamp.model_copy(update=update), frame=found.frame)
        for found in readouts
    ]


def scored_by(readouts: list[Readouts], **update: object) -> list[Readouts]:
    """The readouts as if the metadata of their detectors said otherwise."""
    return [
        restamped([found], metadata=found.stamp.metadata.model_copy(update=update))[0]
        for found in readouts
    ]


def old(readouts: list[Readouts]) -> list[Readouts]:
    """The readouts as if an older version of their detectors had scored them."""
    return scored_by(readouts, version=0)


def markdown(report: Report, results: pl.DataFrame) -> str:
    out = io.StringIO()
    Markdown(out).write(report.tables(results))
    return out.getvalue()


def test_tasks_limit_the_results(catalog: Catalog, readouts: list[Readouts]) -> None:
    results = Report(catalog).results(readouts, ["toy-ai"])
    assert set(results["task"]) == {"toy-ai"}


def test_no_readouts(catalog: Catalog) -> None:
    report = Report(catalog)
    assert report.tables(report.results([], None)) == []


def test_without_detectors_everything_counts(catalog: Catalog, readouts: list[Readouts]) -> None:
    """Readouts of a detector the code doesn't have, and of another version: shown, unflagged."""
    report = Report(catalog)
    results = report.results([*scored_by(readouts, detector="gone"), *old(readouts)])
    assert set(results["detector"]) == {"gone", "fakes.oracle"}
    assert STALE not in markdown(report, results)


def test_another_version_is_flagged(catalog: Catalog, readouts: list[Readouts]) -> None:
    coded = Detector.find("fakes.oracle", None)
    report = Report(catalog)
    assert STALE not in markdown(report, report.results(readouts, None, coded))
    results = report.results(old(readouts), None, coded)
    assert set(results["variant"]) == VARIANTS
    assert f"| toy{STALE} |" in markdown(report, results)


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


def test_board_ranks_by_its_lead(catalog: Catalog, results: pl.DataFrame) -> None:
    """A task's board starts with its lead and has the best variant on top: the highest tpr,
    but the lowest bypass."""
    report = Report(catalog)
    caught = report.board(results, "toy")
    assert caught.frame.columns[2] == "tpr@1%fpr"
    assert set(caught.keys[:2]) == {"fakes.oracle/right", "fakes.oracle/noverdict"}
    humanized = report.board(results, "toy-ai")
    assert humanized.frame.columns[2] == "bypass"
    assert humanized.keys[-1] == "fakes.oracle/human"  # every AI text gets past it


def test_both_formats_render(catalog: Catalog, results: pl.DataFrame) -> None:
    report = Report(catalog)
    console = Console(file=io.StringIO())
    Terminal(console).write(report.tables(results))
    assert isinstance(console.file, io.StringIO)
    for text in [console.file.getvalue(), markdown(report, results)]:
        for name in set(results["task"]) | set(results["variant"]):
            assert name in text
