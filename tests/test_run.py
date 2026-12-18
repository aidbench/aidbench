import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from aidbench.cli import app

SOURCES = ["--sources", "fakes.toy"]


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    runs = tmp_path_factory.mktemp("runs")
    run = ["run", "--detector", "fakes.oracle", "-t", "toy", "-t", "toy-edits", *SOURCES]
    result = CliRunner().invoke(app, [*run, "--device", "cpu", "--out", str(runs)])
    assert result.exit_code == 0, result.output
    assert "compare with others: aidb report" in result.output
    return [str(f) for f in sorted(runs.iterdir())]


@pytest.fixture(scope="module")
def report(folders: list[str], tmp_path_factory: pytest.TempPathFactory) -> list[dict]:
    out = tmp_path_factory.mktemp("report")
    result = CliRunner().invoke(app, ["report", *folders, *SOURCES, "--out", str(out)])
    assert result.exit_code == 0, result.output
    return json.loads((out / "report.json").read_text())


@pytest.mark.parametrize("format", ["ascii", "markdown"])
def test_report_format(folders: list[str], format: str) -> None:
    args = ["report", *folders, *SOURCES, "--format", format]
    result = CliRunner().invoke(app, args, env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    rows = [line.replace("|", " ").split()[:2] for line in result.output.splitlines()]
    for group, n in {"human": "4", "edited": "2", "generated": "1", "all": "7"}.items():
        assert [group, n] in rows
    assert "recall@1%fpr: share of AI rows scored above the cut" in result.output
    assert "spearman_amount: Spearman's rho" in result.output


@pytest.mark.parametrize(
    ("version", "task", "group", "metric", "expected"),
    [
        ("right", "toy", "generated", "recall@1%fpr", 1.0),
        ("right", "toy", "edited", "recall@1%fpr", 1.0),
        ("ai", "toy", "generated", "recall@1%fpr", 0.0),
        ("human", "toy", "generated", "recall@1%fpr", 0.0),
        ("right", "toy", "human", "flag_rate", 0.0),
        ("right", "toy", "generated", "flag_rate", 1.0),
        ("ai", "toy", "human", "flag_rate", 1.0),
        ("noverdict", "toy", "human", "flag_rate", None),
        ("noverdict", "toy", "generated", "recall@1%fpr", 1.0),
        ("right", "toy-edits", "all", "spearman_amount", 1.0),
        ("noverdict", "toy-edits", "all", "spearman_amount", None),
    ],
)
def test_results(
    report: list[dict], version: str, task: str, group: str, metric: str, expected: float | None
) -> None:
    values = [
        r["value"]
        for r in report
        if (r["version"], r["task"], r["group"], r["metric"]) == (version, task, group, metric)
    ]
    assert values == ([] if expected is None else [pytest.approx(expected)])


def test_submission_folder(tmp_path: Path) -> None:
    run = ["run", "--detector", "fakes.oracle", "--version", "right", *SOURCES, "--device", "cpu"]
    result = CliRunner().invoke(app, [*run, "-t", "toy-extra", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    folder = tmp_path / "fakes.oracle-right"
    submission = yaml.safe_load((folder / "submission.yml").read_text())
    assert (submission["detector"], submission["version"]) == ("fakes.oracle", "right")
    assert submission["tasks"] == ["toy-extra"]
    assert submission["splits"] == {"toy/extra": None}
    assert (folder / "toy" / "extra.parquet").exists()
