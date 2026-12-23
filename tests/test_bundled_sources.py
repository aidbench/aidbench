import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from aidbench.catalog import Catalog
from aidbench.detector import DetectorMeta
from aidbench.schema import Schema

CATALOG = Catalog.bundled()


SNAPSHOTS = [name for name, source in CATALOG.sources.items() if source.meta().snapshot]


@pytest.mark.network
@pytest.mark.parametrize("name", list(CATALOG.sources))
def test_build(name: str) -> None:
    source = CATALOG.source(name)
    for split in source.meta().splits:
        rows = source.built(split)
        assert len(rows) > 0
        assert rows["sample_id"].is_unique().all()
        assert rows["sample_id"].str.starts_with(f"{name}:").all()
        assert rows["text"].null_count() == rows["cls"].null_count() == 0


@pytest.mark.network
@pytest.mark.parametrize("name", SNAPSHOTS)
def test_snapshot(name: str) -> None:
    """The pinned snapshot is today's build: after a builder change, rebuild, upload, repin."""
    source = CATALOG.source(name)
    for split in source.meta().splits:
        assert_frame_equal(source.load(split), source.built(split))


@pytest.mark.network
@pytest.mark.parametrize("name", list(CATALOG.tasks))
def test_evaluate(name: str) -> None:
    source, task = CATALOG.task(name)
    rows = source.load(task.split)
    rng = np.random.default_rng(0)
    readouts = pl.DataFrame(
        {
            "sample_id": rows["sample_id"],
            "score": rng.random(len(rows)),
            "verdict": pl.Series(
                rng.choice(["human", "mixed", "ai"], len(rows)), dtype=Schema.VERDICT
            ),
            "amount": rng.random(len(rows)),
        }
    )
    three_way = DetectorMeta(
        variant="random",
        version=1,
        repo=None,
        revision=None,
        reference="tests",
        license="Apache-2.0",
        batch_size=1,
        mixed=True,
    )
    results = task.evaluate(task.rows(rows), readouts, three_way)
    assert set(results["metric"]) == {metric.name() for metric in task.reported()}
    assert results["value"].is_between(-1, 1).all()
