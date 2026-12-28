"""The `aidb` commands end to end, on the fakes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from fakes.toy import Toy
from polars.testing import assert_frame_equal
from typer.testing import CliRunner

from aidbench.cli import app
from aidbench.detector import Detector
from aidbench.errors import AidbError
from aidbench.results import RESULTS_REPO, Readouts

SOURCES = ["--sources", "fakes.toy"]
ORACLE = "fakes.oracle"  # its folder in the results
RUN = ["run", "--detector", "fakes.oracle", "-t", "toy", "-t", "toy-edits", "-t", "toy-ai"]
ONE = ["run", "--detector", "fakes.oracle", "--variant", "right", "-t", "toy-extra", *SOURCES]


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("results")
    result = CliRunner().invoke(app, [*RUN, *SOURCES, "--results", str(root)])
    assert result.exit_code == 0, result.output
    return root


def test_run_stores_the_readouts(results: Path) -> None:
    stamps = [found.stamp for found in Readouts.scan(results)]
    assert {stamp.variant for stamp in stamps} == {"right", "human", "ai", "noverdict"}
    assert {(stamp.detector, stamp.source, stamp.split) for stamp in stamps} == {
        ("fakes.oracle", "toy", "test")
    }


def test_run_one_variant(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, [*ONE, "--results", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert [found.stamp.variant for found in Readouts.scan(tmp_path)] == ["right"]


def section(markdown: str, title: str) -> str:
    """The table of a markdown report under the heading of the variant `right` and `title`."""
    return markdown.split(f"### fakes.oracle right, {title}")[1].split("#")[0]


def test_report_tables(results: Path) -> None:
    """A set is under its lead, and under the flag rates its rows have; the oracle is right."""
    args = ["report", str(results / ORACLE / "right"), *SOURCES, "--format", "markdown"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    # four humans; every AI row above them, of both classes; auroc 1
    assert "| toy | 4 | 1.000 | 1.000 | 1.000 | 1.000 |" in section(result.output, "tpr@1%fpr")
    assert "| toy-ai | 1 | 0.000 |" in section(result.output, "bypass")
    assert "| toy-ai | 1 | 1.000 |" in section(result.output, "flagged, sets without humans")
    assert "| toy | 4 | 0.000 |" in section(result.output, "flagged, humans")
    assert "toy-ai" not in section(result.output, "flagged, humans")


def test_report_without_a_verdict(results: Path) -> None:
    """A variant that ranks and never says human or AI has no flag rates to show."""
    args = ["report", str(results / ORACLE / "noverdict"), *SOURCES, "--format", "markdown"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "tpr@1%fpr" in result.output and "flagged" not in result.output


def test_report_of_several_detectors(results: Path, tmp_path: Path) -> None:
    for found in Readouts.scan(results / ORACLE / "right"):
        found.save(tmp_path)
        theirs = found.stamp.metadata.model_copy(update={"detector": "other"})
        other = found.stamp.model_copy(update={"metadata": theirs})
        Readouts(stamp=other, frame=found.frame).save(tmp_path)
    result = CliRunner().invoke(app, ["report", str(tmp_path), *SOURCES])
    assert result.exit_code == 1
    assert isinstance(result.exception, AidbError)


def test_leaderboard(results: Path, tmp_path: Path) -> None:
    """A row per variant, the best first; a dash where a variant has no verdict. A variant is
    named and sized as its description says, and by its detector and variant without a name."""
    args = ["leaderboard", str(results), *SOURCES, "--format", "markdown", "--out", str(tmp_path)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    # the size, tpr@1%fpr and its error, tpr@5%fpr, auroc, then the flagged humans, AI and
    # humanized AI, and the f1 of a three-way verdict
    assert (
        "| fakes.oracle right | — | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 |"
        in result.output
    )
    assert (
        "| fakes.oracle noverdict | — | 1.000 | 0.000 | 1.000 | 1.000 | — | — | — | — |"
        in result.output
    )
    assert (
        "| Calls AI | 1B | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 | 1.000 | 1.000 | — |"
        in result.output
    )
    assert result.output.index("oracle right") < result.output.index("Calls AI")
    assert "| sets |  | 1 |  | 1 | 1 | 1 | 1 | 1 | 1 |" in result.output
    rows = json.loads((tmp_path / "leaderboard.json").read_text())
    assert {row["variant"]: row["auroc"] for row in rows}["human"] == pytest.approx(0.5)


def test_leaderboard_in_a_terminal(results: Path) -> None:
    args = ["leaderboard", str(results), *SOURCES]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    for name in ["right", "noverdict", "tpr@1%fpr", "humanized", "sets"]:
        assert name in result.output


def test_site(results: Path, tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["site", str(results), *SOURCES, "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "site.json").is_file()


def test_report_out(results: Path, tmp_path: Path) -> None:
    args = ["report", str(results / ORACLE), *SOURCES, "--out", str(tmp_path)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    rows = json.loads((tmp_path / "report.json").read_text())
    values = {(r["variant"], r["task"], r["scope"], r["metric"]): r["value"] for r in rows}
    assert values["right", "toy", "all", "auroc"] == pytest.approx(1.0)
    assert values["ai", "toy", "all", "auroc"] == pytest.approx(0.5)
    assert values["human", "toy-ai", "all", "bypass"] == pytest.approx(1.0)
    assert not any(r["stale"] for r in rows)


@pytest.mark.parametrize("format", ["ascii", "markdown"])
def test_report_formats(results: Path, format: str) -> None:
    args = ["report", str(results / ORACLE), *SOURCES, "--format", format]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    for name in ["toy", "toy-edits", "toy-ai", "right", "noverdict", "tpr@1%fpr", "bypass"]:
        assert name in result.output


def test_list() -> None:
    args = ["list", *SOURCES, "--detector", "fakes.oracle"]
    result = CliRunner().invoke(app, args, env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    for name in ["toy-extra", "toy-edits", "fakes.oracle", "noverdict", *Detector.bundled()]:
        assert name in result.output


def test_build_out(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["build", "toy", *SOURCES, "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    for split in ["test", "extra"]:
        written = pl.read_parquet(tmp_path / "toy" / f"{split}.parquet")
        assert_frame_equal(written, Toy().built(split))


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--detector", "fakes.oracle", "-t", "nope"],
        ["run", "--detector", "fakes.oracle", "-t", "toy", "--sources", "fakes.missing"],
        ["run", "--detector", "nope", "-t", "toy", *SOURCES],
        ["run", "--detector", "fakes.oracle", "--variant", "nope", "-t", "toy", *SOURCES],
        ["build", "nope"],
        ["report", "nope"],
        ["leaderboard", "nope"],
    ],
)
def test_mistakes(args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # nothing is written to the repo's results
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert isinstance(result.exception, AidbError)
    assert not list(tmp_path.rglob("*.parquet"))


def test_report_without_the_tasks(results: Path) -> None:
    """The toy tasks are unknown without `--sources`: nothing to show."""
    result = CliRunner().invoke(app, ["report", str(results / ORACLE)])
    assert result.exit_code == 1


def test_publish_hint_for_bundled_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outside = CliRunner().invoke(app, [*ONE, "--results", str(tmp_path / "outside")])
    assert outside.exit_code == 0 and RESULTS_REPO not in outside.output
    monkeypatch.setattr(Detector, "bundled", staticmethod(lambda: ["fakes.oracle"]))
    bundled = CliRunner().invoke(app, [*ONE, "--results", str(tmp_path / "bundled")])
    assert bundled.exit_code == 0 and RESULTS_REPO in bundled.output


def test_launch(results: Path, tmp_path: Path) -> None:
    """Two processes on uneven shares write what one does, and reuse it on the next run."""
    launch = [sys.executable, "-m", "accelerate.commands.launch", "--cpu", "--num_processes", "2"]
    command = [*launch, "-m", "aidbench", *RUN, *SOURCES, "--results", str(tmp_path)]
    env = os.environ | {"PYTHONPATH": str(Path(__file__).parent)}
    subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    written = sorted(tmp_path.rglob("*.parquet"))
    assert len(written) == len(list(results.rglob("*.parquet")))
    for path in written:
        alone = results / path.relative_to(tmp_path)
        assert_frame_equal(pl.read_parquet(path), pl.read_parquet(alone))
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*") if path.is_file()}
    subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    after = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*") if path.is_file()}
    assert after == before
