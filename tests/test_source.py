import polars as pl
import pytest
from fakes.toy import ROWS, Toy
from polars.testing import assert_frame_equal

from aidbench.errors import AidbError
from aidbench.schema import Schema
from aidbench.source import Source


def test_built_is_in_the_schema() -> None:
    toy = Toy()
    rows = toy.built("test")
    assert rows.schema == Schema.of(toy.columns())
    assert len(rows) == len(ROWS)
    assert rows["sample_id"].is_unique().all()


def test_load_builds_without_a_snapshot() -> None:
    toy = Toy()
    assert_frame_equal(toy.load("extra"), toy.built("extra"))


def test_unknown_split() -> None:
    with pytest.raises(AidbError):
        Toy().load("nope")
    with pytest.raises(AidbError):
        Toy().built("nope")


@pytest.mark.parametrize(
    ("source", "text", "distance"),
    [
        ("a b c d", "a b c d", 0.0),
        ("a b c d", "w x y z", 1.0),
        ("a b c d", "a b y z", 0.5),
        ("a b", "a b c d", 0.5),  # of the longer text
    ],
)
def test_word_distance(source: str, text: str, distance: float) -> None:
    assert Source.word_distance(source, text) == pytest.approx(distance)


def test_with_distance_measures_edits_only() -> None:
    rows = pl.DataFrame(
        {
            "cls": ["human", "edited", "edited", "generated"],
            "source": ["a b", "a b", " ", "a b"],
            "text": ["a b", "a c", "a c", "x y"],
        }
    )
    out = Source.with_distance(rows, "source", "text")
    assert out.drop("changed").equals(rows)
    assert out["changed"].to_list() == [None, 0.5, None, None]
