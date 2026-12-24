import pytest
import torch

from aidbench.detector import READOUTS, Detector

DETECTORS = [  # one with weights is slow: off by default
    pytest.param(d, marks=pytest.mark.detectors) if d.meta().repo else d
    for name in Detector.bundled()
    for d in Detector.find(name, None)
]
TEXTS = ["The quick brown fox jumps over the lazy dog. " * 100, ""]


@pytest.mark.parametrize("detector", DETECTORS, ids=lambda d: f"{d.name()}-{d.meta().variant}")
def test_predict(detector: Detector) -> None:
    detector.load(torch.device("cpu"))
    out = detector.predict(detector.prepare(TEXTS))
    assert len(out) == len(TEXTS)
    assert out["score"].null_count() == 0
    assert set(out.columns) <= set(READOUTS)
