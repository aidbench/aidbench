import polars as pl
import pytest
import torch

from aidbench.detector import INPUTS, READOUTS, Detector

DETECTORS = [  # one with weights is slow: off by default
    pytest.param(d, marks=pytest.mark.detectors) if d.meta().repo else d
    for name in Detector.bundled()
    for d in Detector.find(name, None)
]
ROWS = pl.DataFrame(
    {
        "source": ["tests", "tests"],
        "split": ["test", "test"],
        "sample_id": ["tests:0", "tests:1"],
        "text": ["The quick brown fox jumps over the lazy dog. " * 100, ""],
    },
    schema=INPUTS,
)


@pytest.mark.parametrize("detector", DETECTORS, ids=lambda d: f"{d.name()}-{d.meta().variant}")
def test_predict(detector: Detector) -> None:
    detector.load(torch.device("cpu"))
    out = detector.predict(ROWS)
    assert len(out) == len(ROWS)
    assert out["score"].null_count() == 0
    assert set(out.columns) <= set(READOUTS)
