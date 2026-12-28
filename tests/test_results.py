from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from aidbench.detector import READOUTS, Metadata
from aidbench.errors import AidbError
from aidbench.results import Readouts, Stamp

MINE = Metadata(detector="mine", variant="base", version=1, mixed=False, aidbench="0.0.0")
STAMP = Stamp(metadata=MINE, source="toy", split="test", revision="abc", rows=2)


def restamped(**update: object) -> Stamp:
    """`STAMP` as if its detector's metadata said otherwise."""
    return STAMP.model_copy(update={"metadata": MINE.model_copy(update=update)})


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
    "fresh",
    [
        restamped(version=2),
        STAMP.model_copy(update={"revision": "def"}),
        STAMP.model_copy(update={"revision": None}),
        STAMP.model_copy(update={"rows": 3}),
    ],
)
def test_stale(fresh: Stamp) -> None:
    assert STAMP.stale(fresh) is not None


def test_another_package_version_is_not_stale() -> None:
    assert STAMP.stale(restamped(aidbench="9.9")) is None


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
    other = restamped(variant="large")
    extra = restamped(detector="theirs").model_copy(update={"split": "extra"})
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
