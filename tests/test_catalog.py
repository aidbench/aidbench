import polars as pl
import pytest
from fakes.clash import Clash
from fakes.toy import Toy

from aidbench.catalog import Catalog
from aidbench.errors import AidbError
from aidbench.metrics.auroc import Auroc
from aidbench.task import Task


def task(name: str, split: str = "test") -> Task:
    return Task(name=name, split=split, lead=Auroc(), metrics=[], leaderboard=None)


def test_bundled() -> None:
    catalog = Catalog.bundled()
    assert catalog.sources and catalog.tasks
    for name, (source, found) in catalog.tasks.items():
        assert found.name == name
        assert catalog.source(source.meta().name) is source
        assert found.split in source.meta().splits


def test_empty() -> None:
    catalog = Catalog()
    assert not catalog.sources and not catalog.tasks


def test_a_source_brings_its_tasks() -> None:
    toy = Toy()
    catalog = Catalog([toy])
    assert catalog.source("toy") is toy
    assert set(catalog.tasks) == {found.name for found in toy.tasks()}
    source, found = catalog.task("toy-extra")
    assert source is toy and found.split == "extra"


def test_unknown_names(catalog: Catalog) -> None:
    with pytest.raises(AidbError):
        catalog.source("nope")
    with pytest.raises(AidbError):
        catalog.task("nope")


def test_scan() -> None:
    assert [type(source) for source in Catalog.scan("fakes.clash")] == [Clash]
    with pytest.raises(AidbError):
        Catalog.scan("fakes.missing")


def test_two_sources_of_a_name() -> None:
    with pytest.raises(AidbError):
        Catalog([Toy(), Toy()])


def test_two_tasks_of_a_name() -> None:
    with pytest.raises(AidbError):
        Catalog([Toy(), Clash()])


def test_add_task() -> None:
    """A task from outside the source is found like the source's own."""
    catalog = Catalog([Toy()])
    mine = task("toy-short").model_copy(update={"where": pl.col("text").str.len_chars() < 10})
    catalog.add_task("toy", mine)
    source, found = catalog.task("toy-short")
    assert source is catalog.source("toy") and found is mine


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("nope", task("mine")),  # no such source
        ("toy", task("mine", split="nope")),  # no such split
        ("toy", task("toy-edits")),  # the name is taken
    ],
)
def test_add_task_mistakes(source: str, found: Task) -> None:
    catalog = Catalog([Toy()])
    with pytest.raises(AidbError):
        catalog.add_task(source, found)
    assert set(catalog.tasks) == {own.name for own in Toy().tasks()}
