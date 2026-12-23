"""The row schema every source loads into."""

import polars as pl

PANGRAM = {  # the labels of Pangram's API as verdicts
    "Unlikely AI": "human",
    "Possibly AI": "mixed",
    "Likely AI": "ai",
    "Highly Likely AI": "ai",
}


class Schema:
    CLASS = pl.Enum(["human", "edited", "generated"])
    VERDICT = pl.Enum(["human", "mixed", "ai"])  # a detector's, or a vendor's stored `<x>_pred`
    REQUIRED = pl.Schema(
        {
            "sample_id": pl.String,  # "<source>:<row>"
            "text": pl.String,  # as upstream has it
            "cls": CLASS,
        }
    )
    OPTIONAL = pl.Schema(
        {
            "doc_id": pl.String,  # rows of one source document share it
            "domain": pl.String,
            "model": pl.String,  # "" on human rows
            "condition": pl.String,  # the cohort the source's paper reports on
            "words_changed": pl.Float32,  # null on human rows, 1 on generated
        }
    )

    @staticmethod
    def of(own: pl.Schema) -> pl.Schema:
        return pl.Schema({**Schema.REQUIRED, **Schema.OPTIONAL, **own})

    @staticmethod
    def conform(
        df: pl.DataFrame, required: pl.Schema, optional: pl.Schema, own: pl.Schema
    ) -> pl.DataFrame:
        """`df` in the three schemas, in their order; a missing optional column is null."""
        schema = pl.Schema({**required, **optional, **own})
        missing = [c for c in [*required, *own] if c not in df.columns]
        undeclared = [c for c in df.columns if c not in schema]
        if missing or undeclared:
            raise ValueError(f"schema: missing columns {missing}, undeclared {undeclared}")
        nulls = [pl.lit(None, t).alias(c) for c, t in optional.items() if c not in df]
        return df.with_columns(nulls).select(schema.names()).cast(schema)

    @staticmethod
    def rows(df: pl.DataFrame, own: pl.Schema) -> pl.DataFrame:
        """`df` in the row schema with a source's `own` columns."""
        return Schema.conform(df, Schema.REQUIRED, Schema.OPTIONAL, own)
