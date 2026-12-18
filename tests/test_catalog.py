import pytest
from typer.testing import CliRunner

from aidbench.catalog import Catalog
from aidbench.cli import app
from aidbench.detector import Detector


def test_list() -> None:
    args = ["list", "--sources", "fakes.toy", "--detector", "fakes.oracle"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    for line in ["task toy:", "task toy-extra:", "task toy-edits:", "source toy:"]:
        assert line in result.output
    assert "['right', 'human', 'ai', 'noverdict']" in result.output


@pytest.mark.parametrize("version", ["right", "human", "ai", "noverdict"])
def test_find_version(version: str) -> None:
    [found] = Detector.find("fakes.oracle", version)
    assert found.meta().version == version


def test_task_names_unique() -> None:
    with pytest.raises(ValueError, match="two tasks named 'toy'"):
        Catalog(["fakes.toy", "fakes.clash"])
