"""What the test files share: the toy catalog, the oracles' readouts and their results."""

import polars as pl
import pytest
from fakes.toy import Toy

from aidbench.catalog import Catalog
from aidbench.detector import Detector
from aidbench.report import Report
from aidbench.results import Readouts
from aidbench.runner import Runner

TASKS = ["toy", "toy-extra", "toy-edits", "toy-ai"]


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return Catalog([Toy()])


@pytest.fixture(scope="session")
def readouts(catalog: Catalog, tmp_path_factory: pytest.TempPathFactory) -> list[Readouts]:
    """Every oracle variant on both toy splits."""
    root = tmp_path_factory.mktemp("readouts")
    return [
        found
        for detector in Detector.find("fakes.oracle", None)
        for found in Runner(detector, catalog, root).run(TASKS)
    ]


@pytest.fixture(scope="session")
def results(catalog: Catalog, readouts: list[Readouts]) -> pl.DataFrame:
    return Report(catalog).results(readouts, TASKS)
