import pytest
from typer.testing import CliRunner

from aidbench.catalog import Catalog
from aidbench.cli import app
from aidbench.detector import Detector
from aidbench.errors import AidbError


def test_list() -> None:
    args = ["list", "--sources", "fakes.toy", "--detector", "fakes.oracle"]
    result = CliRunner().invoke(app, args, env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    lines = [line.split() for line in result.output.splitlines()]
    assert [line[:3] for line in lines if line[:1] == ["fakes.oracle"]] == [
        ["fakes.oracle", variant, "1"] for variant in ["right", "human", "ai", "noverdict"]
    ]
    assert {"toy", "toy-extra", "toy-edits"} <= {line[0] for line in lines if line}


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["-t", "nope"], "no task 'nope'; tasks: wasitai"),
        (["-t", "toy", "--sources", "fakes.missing"], "no module 'fakes.missing'"),
        (["-t", "toy", "--detector", "nope"], "no detector 'nope'; bundled:"),
        (["-t", "toy", "--variant", "nope"], "detector fakes.oracle: no variant 'nope'"),
    ],
)
def test_run_mistakes(args: list[str], message: str) -> None:
    run = ["run", "--detector", "fakes.oracle", "--device", "cpu", *args]
    result = CliRunner().invoke(app, run)
    assert isinstance(result.exception, AidbError)
    assert str(result.exception).startswith(message)


@pytest.mark.parametrize("variant", ["right", "human", "ai", "noverdict"])
def test_find_variant(variant: str) -> None:
    [found] = Detector.find("fakes.oracle", variant)
    assert found.meta().variant == variant


def test_task_names_unique() -> None:
    with pytest.raises(AidbError, match="two tasks named 'toy'"):
        Catalog(["fakes.toy", "fakes.clash"])
