from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from aidbench.detector import READOUTS
from aidbench.errors import AidbError
from aidbench.results import Readouts, Stamp

STAMP = Stamp(
    detector="mine",
    variant="base",
    meta={"variant": "base", "version": 1, "batch_size": 2},
    source="toy",
    split="test",
    revision="abc",
    rows=2,
    aidbench="0.0.0",
)
FRAME = pl.DataFrame(
    {
        "sample_id": ["toy:0", "toy:1"],
        "score": [0.1, 0.9],
        "verdict": ["human", "ai"],
        "amount": [None, 1.0],
    },
    schema={"sample_id": pl.String, **READOUTS},
)


def test_same_stamp_is_current() -> None:
    assert STAMP.stale(STAMP) is None


@pytest.mark.parametrize(
    "update",
    [{"meta": STAMP.meta | {"version": 2}}, {"revision": "def"}, {"revision": None}, {"rows": 3}],
)
def test_stale(update: dict) -> None:
    assert STAMP.stale(STAMP.model_copy(update=update)) is not None


@pytest.mark.parametrize("update", [{"meta": STAMP.meta | {"batch_size": 8}}, {"aidbench": "9.9"}])
def test_not_stale(update: dict) -> None:
    assert STAMP.stale(STAMP.model_copy(update=update)) is None


def test_layout(tmp_path: Path) -> None:
    """The layout the results repo is published in."""
    Readouts(stamp=STAMP, frame=FRAME).save(tmp_path)
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["mine/base/toy/test.parquet", "mine/base/toy/test.yml"]


def test_save_and_load(tmp_path: Path) -> None:
    path = Readouts(stamp=STAMP, frame=FRAME).save(tmp_path)
    loaded = Readouts.load(path)
    assert loaded.stamp == STAMP
    assert_frame_equal(loaded.frame, FRAME)


def test_scan(tmp_path: Path) -> None:
    """The root, a detector folder and a variant folder give what is under them."""
    other = STAMP.model_copy(update={"variant": "large"})
    extra = STAMP.model_copy(update={"detector": "theirs", "split": "extra"})
    for stamp in [STAMP, other, extra]:
        Readouts(stamp=stamp, frame=FRAME).save(tmp_path)
    assert len(Readouts.scan(tmp_path)) == 3
    assert {r.stamp.variant for r in Readouts.scan(tmp_path / "mine")} == {"base", "large"}
    assert [r.stamp for r in Readouts.scan(tmp_path / "mine" / "large")] == [other]


def test_scan_of_no_folder(tmp_path: Path) -> None:
    with pytest.raises(AidbError):
        Readouts.scan(tmp_path / "nope")


@pytest.mark.network
def test_fetch() -> None:
    folder, sha = Readouts.fetch(None)
    assert len(sha) == 40
    assert Readouts.scan(folder)
