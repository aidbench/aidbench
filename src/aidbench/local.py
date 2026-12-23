"""A source of rows you already have: a frame or a parquet file per split."""

from pathlib import Path

import polars as pl

from aidbench.schema import Schema
from aidbench.source import Source, SourceMeta
from aidbench.task import Task


class Local(Source):
    def __init__(
        self, name: str, splits: dict[str, Path | pl.DataFrame], tasks: list[Task]
    ) -> None:
        self.name = name
        self.splits = splits  # in the row schema, with `sample_id`, `text` and `cls`
        self.scored = tasks

    def meta(self) -> SourceMeta:
        return SourceMeta(name=self.name, splits=list(self.splits))

    def columns(self) -> pl.Schema:
        """The columns of its first split that the row schema doesn't have."""
        first = next(iter(self.splits.values()))
        found = first.schema if isinstance(first, pl.DataFrame) else pl.read_parquet_schema(first)
        return pl.Schema({c: t for c, t in found.items() if c not in Schema.of(pl.Schema())})

    def build(self, split: str) -> pl.DataFrame:
        rows = self.splits[split]
        return rows if isinstance(rows, pl.DataFrame) else pl.read_parquet(rows)

    def tasks(self) -> list[Task]:
        return self.scored
