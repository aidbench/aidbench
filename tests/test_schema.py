import polars as pl
import pytest

from aidbench.schema import Schema

ROWS = pl.DataFrame(
    {"sample_id": ["a:0", "a:1"], "text": ["x", "y"], "cls": ["human", "generated"]}
)
OWN = pl.Schema({"distance": pl.Float32})
NONE = pl.Schema()
OWN_INT = pl.Schema({"length": pl.Int32})


def test_optional_columns_are_null() -> None:
    out = Schema.rows(ROWS, NONE)
    assert out.schema == Schema.of(NONE)
    assert out["domain"].null_count() == len(ROWS)
    assert out["sample_id"].to_list() == ROWS["sample_id"].to_list()


def test_own_columns_are_cast() -> None:
    out = Schema.rows(ROWS.with_columns(distance=pl.lit(1), domain=pl.lit("news")), OWN)
    assert out.schema == Schema.of(OWN)
    assert out["domain"].to_list() == ["news", "news"]


@pytest.mark.parametrize(
    ("frame", "own"),
    [
        (ROWS.drop("cls"), NONE),  # a required column is missing
        (ROWS, OWN),  # an own column is missing
        (ROWS.with_columns(extra=pl.lit(1)), NONE),  # an undeclared column
    ],
)
def test_wrong_columns(frame: pl.DataFrame, own: pl.Schema) -> None:
    with pytest.raises(ValueError):
        Schema.rows(frame, own)


def test_unknown_class() -> None:
    with pytest.raises(pl.exceptions.PolarsError):
        Schema.rows(ROWS.with_columns(cls=pl.lit("robot")), NONE)


def test_conform_any_schemas() -> None:
    """Required, optional and own columns of any schema, in that order."""
    required, optional = pl.Schema({"score": pl.Float32}), pl.Schema({"amount": pl.Float32})
    out = Schema.conform(pl.DataFrame({"length": [3], "score": [1]}), required, optional, OWN_INT)
    assert out.schema == pl.Schema({"score": pl.Float32, "amount": pl.Float32, "length": pl.Int32})
    assert out.row(0) == (1.0, None, 3)
    with pytest.raises(ValueError):
        Schema.conform(pl.DataFrame({"amount": [0.5]}), required, optional, NONE)
