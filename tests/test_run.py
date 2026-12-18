import json
import os
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal
from typer.testing import CliRunner

from aidbench.catalog import Catalog
from aidbench.cli import app
from aidbench.detector import Detector
from aidbench.results import Readouts

SOURCES = ["--sources", "fakes.toy"]


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("results")
    run = ["run", "--detector", "fakes.oracle", "-t", "toy", "-t", "toy-edits", "-t", "toy-ai"]
    result = CliRunner().invoke(app, [*run, *SOURCES, "--results", str(root)])
    assert result.exit_code == 0, result.output
    assert f"all results: aidb report {root}" in result.output
    assert "to publish" not in result.output  # not a bundled detector
    return root


@pytest.fixture(scope="module")
def report(results: Path, tmp_path_factory: pytest.TempPathFactory) -> list[dict]:
    out = tmp_path_factory.mktemp("report")
    result = CliRunner().invoke(app, ["report", str(results), *SOURCES, "--out", str(out)])
    assert result.exit_code == 0, result.output
    return json.loads((out / "report.json").read_text())


@pytest.mark.parametrize("format", ["ascii", "markdown"])
def test_report_format(results: Path, format: str) -> None:
    args = ["report", str(results), *SOURCES, "--format", format]
    result = CliRunner().invoke(app, args, env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    lines = [line.replace("|", " ").replace("*", "").split() for line in result.output.splitlines()]
    toy = [line for line in lines if len(line) == 9 and line[0] == "fakes.oracle"]
    auroc = [float(line[2]) for line in toy]
    assert len(toy) == 4 and auroc == sorted(auroc, reverse=True)
    assert ["fakes.oracle", "right", *["1.000"] * 3, "0.000", *["1.000"] * 3] in toy
    binary = ["fakes.oracle", "ai", "0.500", "0.000", "0.000", *["1.000"] * 3, "—"]  # no f1
    assert binary in toy
    assert "toy (toy/test, 4 human, 2 edited, 1 generated)\n" in result.output
    assert "toy-edits (toy/test, 7 rows)\n" in result.output


def test_report_bold(results: Path) -> None:
    """The best three of each column but the lead, ties past the third not."""
    args = ["report", str(results), *SOURCES, "--format", "markdown"]
    result = CliRunner().invoke(app, args)
    assert "| right | 1.000 | **1.000** | **1.000** | **0.000** |" in result.output
    assert "| ai | 0.500 | 0.000 | 0.000 | **1.000** |" in result.output


def test_report_lead_scope(results: Path) -> None:
    """A lead in one class scope sorts its board."""
    args = ["report", str(results), *SOURCES, "--format", "markdown"]
    result = CliRunner().invoke(app, args)
    section = result.output.split("## toy-ai\n")[1].split("##")[0]
    assert "toy-ai (toy/test, 1 generated)" in section
    assert "| detector | variant | flagged: generated | bypass |" in section
    rows = [line.split("|")[2:4] for line in section.splitlines() if line.startswith("| fakes")]
    assert [variant.strip() for variant, _ in rows][-1] == "human"
    assert [flagged.strip() for _, flagged in rows] == ["1.000", "1.000", "0.000"]


@pytest.mark.parametrize(
    ("variant", "task", "scope", "metric", "expected"),
    [
        ("right", "toy", "all", "auroc", 1.0),
        ("ai", "toy", "all", "auroc", 0.5),
        ("human", "toy", "all", "auroc", 0.5),
        ("right", "toy", "generated", "tpr@1%fpr", 1.0),
        ("right", "toy", "edited", "tpr@1%fpr", 1.0),
        ("right", "toy", "human", "tpr@1%fpr", None),
        ("ai", "toy", "generated", "tpr@1%fpr", 0.0),
        ("human", "toy", "generated", "tpr@1%fpr", 0.0),
        ("right", "toy", "human", "flagged", 0.0),
        ("right", "toy", "generated", "flagged", 1.0),
        ("ai", "toy", "human", "flagged", 1.0),
        ("noverdict", "toy", "human", "flagged", None),
        ("noverdict", "toy", "generated", "tpr@1%fpr", 1.0),
        ("right", "toy", "all", "f1", 1.0),
        ("ai", "toy", "all", "f1", None),  # a binary detector
        ("human", "toy", "all", "f1", None),
        ("noverdict", "toy", "all", "f1", None),
        ("right", "toy-edits", "all", "spearman_amount", 1.0),
        ("noverdict", "toy-edits", "all", "spearman_amount", None),
        ("right", "toy-edits", "all", "1-gap", 1.0),
        ("human", "toy-edits", "all", "1-gap", 0.75),
        ("ai", "toy-edits", "all", "1-gap", 0.25),
        ("noverdict", "toy-edits", "all", "1-gap", None),
        ("right", "toy-ai", "generated", "flagged", 1.0),
        ("human", "toy-ai", "generated", "flagged", 0.0),
        ("noverdict", "toy-ai", "generated", "flagged", None),
        ("right", "toy-ai", "all", "bypass", 0.0),
        ("human", "toy-ai", "all", "bypass", 1.0),
        ("noverdict", "toy-ai", "all", "bypass", None),
    ],
)
def test_results(
    report: list[dict], variant: str, task: str, scope: str, metric: str, expected: float | None
) -> None:
    values = [
        r["value"]
        for r in report
        if (r["variant"], r["task"], r["scope"], r["metric"]) == (variant, task, scope, metric)
    ]
    assert values == ([] if expected is None else [pytest.approx(expected)])


def test_build_out(tmp_path: Path) -> None:
    args = ["build", "toy", *SOURCES, "--out", str(tmp_path)]
    result = CliRunner().invoke(app, args, env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    rows = [line.split()[:5] for line in result.output.splitlines()]
    assert ["test", "7", "4", "2", "1"] in rows
    assert "publish: hf upload aidbench/data" in result.output
    toy = Catalog(["fakes.toy"]).source("toy")
    for split in ["test", "extra"]:
        written = pl.read_parquet(tmp_path / "toy" / f"{split}.parquet")
        assert_frame_equal(written, toy.built(split))


RUN = ["run", "--detector", "fakes.oracle", "--variant", "right", "-t", "toy-extra", *SOURCES]


def test_results_layout(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, [*RUN, "--results", str(tmp_path)])
    assert result.exit_code == 0, result.output
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert sorted(p.relative_to(tmp_path).as_posix() for p in files) == [
        "fakes.oracle/right/toy/extra.parquet",
        "fakes.oracle/right/toy/extra.yml",
    ]
    stamp = yaml.safe_load((tmp_path / "fakes.oracle/right/toy/extra.yml").read_text())
    assert stamp["meta"]["variant"] == "right"
    assert {k: v for k, v in stamp.items() if k not in {"meta", "aidbench"}} == {
        "detector": "fakes.oracle",
        "variant": "right",
        "source": "toy",
        "split": "extra",
        "revision": None,
        "rows": 7,
    }


@pytest.mark.parametrize(
    ("edit", "args", "message"),
    [
        ({}, [], "current, reusing 7 readouts"),
        ({}, ["--rescore"], "--rescore, scoring"),
        ({"meta": {"version": 0}}, [], "version changed (0 → 1), scoring"),
        ({"meta": {"batch_size": 3}}, [], "current, reusing 7 readouts"),  # only version counts
        ({"revision": "abc"}, [], "data revision changed (abc → None), scoring"),
        ({"rows": 3}, [], "data changed (3 → 7 rows), scoring"),
    ],
)
def test_reuse(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, edit: dict, args: list[str], message: str
) -> None:
    run = [*RUN, "--results", str(tmp_path)]
    path = tmp_path / "fakes.oracle/right/toy/extra"
    assert CliRunner().invoke(app, run).exit_code == 0
    assert f"{path}: not scored yet, scoring" in caplog.messages
    stamp = yaml.safe_load(path.with_suffix(".yml").read_text())
    stamp = stamp | {k: v for k, v in edit.items() if k != "meta"}
    stamp["meta"] |= edit.get("meta", {})
    path.with_suffix(".yml").write_text(yaml.safe_dump(stamp))
    caplog.clear()
    assert CliRunner().invoke(app, [*run, *args]).exit_code == 0
    assert f"{path}: {message}" in caplog.messages
    assert any("loading on" in m for m in caplog.messages) == message.endswith("scoring")


def test_publish_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Detector, "bundled", staticmethod(lambda: ["fakes.oracle"]))
    result = CliRunner().invoke(app, [*RUN, "--results", str(tmp_path)])
    assert result.exit_code == 0, result.output
    upload = f"hf upload aidbench/results {tmp_path / 'fakes.oracle'} fakes.oracle"
    assert f"to publish: {upload} --repo-type dataset" in result.output


def edit_stamp(root: Path, **fields: object) -> None:
    path = root / "fakes.oracle/right/toy/extra.yml"
    stamp = yaml.safe_load(path.read_text())
    stamp["meta"]["version"] = fields.pop("version", stamp["meta"]["version"])
    path.write_text(yaml.safe_dump(stamp | fields))


def test_report_stale(tmp_path: Path) -> None:
    """A result of another version is shown, flagged."""
    assert CliRunner().invoke(app, [*RUN, "--results", str(tmp_path)]).exit_code == 0
    edit_stamp(tmp_path, version=0)
    out = tmp_path / "out"
    args = ["report", str(tmp_path), *SOURCES, "--format", "markdown", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "| fakes.oracle | right† | 1.000 |" in result.output
    assert "† scored by another version of the detector" in result.output
    rows = json.loads((out / "report.json").read_text())
    assert rows and all(r["stale"] for r in rows)


def test_report_current(results: Path) -> None:
    args = ["report", str(results), *SOURCES, "--format", "markdown"]
    result = CliRunner().invoke(app, args)
    assert "†" not in result.output


def test_report_unknown(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A result of a detector the code doesn't have is skipped."""
    assert CliRunner().invoke(app, [*RUN, "--results", str(tmp_path)]).exit_code == 0
    edit_stamp(tmp_path, variant="gone")
    result = CliRunner().invoke(app, ["report", str(tmp_path), *SOURCES])
    assert result.exit_code == 1
    assert "fakes.oracle gone: no such detector variant in the code; skipped" in caplog.messages


def test_report_revision_of_folder(results: Path) -> None:
    result = CliRunner().invoke(app, ["report", str(results), *SOURCES, "--revision", "abc"])
    assert result.exit_code == 1


@pytest.mark.network
def test_fetch() -> None:
    folder, sha = Readouts.fetch(None)
    assert (folder / "README.md").exists() and len(sha) == 40
    Readouts.scan(folder)


def test_launch(results: Path, tmp_path: Path) -> None:
    """Two processes on uneven shares write what one does, and say it once."""
    run = ["run", "--detector", "fakes.oracle", "-t", "toy", "-t", "toy-edits", *SOURCES]
    launch = [sys.executable, "-m", "accelerate.commands.launch", "--cpu", "--num_processes", "2"]
    command = [*launch, "-m", "aidbench", *run, "--results", str(tmp_path)]
    env = os.environ | {"PYTHONPATH": str(Path(__file__).parent)}
    first = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    assert first.stdout.count("toy (toy/test") == 1
    assert first.stderr.count("not scored yet, scoring") == 4
    for path in results.rglob("*.parquet"):
        launched = tmp_path / path.relative_to(results)
        assert_frame_equal(pl.read_parquet(launched), pl.read_parquet(path))
    second = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    assert second.stderr.count("current, reusing 7 readouts") == 4
    assert "scoring" not in second.stderr
