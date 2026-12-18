import numpy as np
import polars as pl
import pytest

from aidbench.catalog import Catalog

CATALOG = Catalog([])


@pytest.mark.network
@pytest.mark.parametrize("name", list(CATALOG.sources))
def test_build(name: str) -> None:
    source = CATALOG.source(name)
    for split in source.meta().splits:
        rows = source.load(split, "main")
        assert len(rows) > 0
        assert rows["sample_id"].is_unique().all()
        assert rows["sample_id"].str.starts_with(f"{name}:").all()
        assert rows["text"].null_count() == rows["cls"].null_count() == 0


@pytest.mark.network
@pytest.mark.parametrize("name", list(CATALOG.tasks))
def test_evaluate(name: str) -> None:
    source, task = CATALOG.task(name)
    rows = source.load(task.split, "main")
    rng = np.random.default_rng(0)
    readouts = pl.DataFrame(
        {
            "sample_id": rows["sample_id"],
            "score": rng.random(len(rows)),
            "flag": rng.random(len(rows)) > 0.5,
            "amount": rng.random(len(rows)),
        }
    )
    results = task.evaluate(rows, readouts)
    assert set(results["metric"]) == {metric.name() for metric in task.metrics}
    assert results["value"].is_between(-1, 1).all()
