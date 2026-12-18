"""A source: an eval set built from its upstream into the row schema, and the tasks on it."""

import logging
from abc import ABC, abstractmethod
from typing import cast

import polars as pl
from datasets import Dataset, load_dataset
from pydantic import BaseModel

from aidbench.errors import AidbError
from aidbench.schema import Schema
from aidbench.task import Task

DATA_REPO = "aidbench/data"
log = logging.getLogger(__name__)


class SourceMeta(BaseModel, frozen=True):
    name: str
    description: str
    upstream: str  # where `build` downloads from
    revision: str | None  # the upstream revision `build` pins
    license: str
    citation: str
    splits: list[str]
    cached: bool  # loaded from `DATA_REPO`; otherwise built by the user


class Source(ABC):
    @abstractmethod
    def meta(self) -> SourceMeta: ...

    @abstractmethod
    def build(self, split: str) -> Dataset:
        """The split's rows from upstream in the row schema, through `datasets` and its cache."""

    @abstractmethod
    def tasks(self) -> list[Task]: ...

    def columns(self) -> pl.Schema:
        """The source's own columns, stored vendor verdicts (`<detector>_pred`) included."""
        return pl.Schema()

    def load(self, split: str, revision: str | None) -> pl.DataFrame:
        """A split from `DATA_REPO` at `revision` when cached, else built."""
        meta = self.meta()
        if split not in meta.splits:
            raise AidbError(f"source {meta.name} has no split {split!r}, only {meta.splits}")
        if not meta.cached:
            pinned = f"@{meta.revision[:7]}" if meta.revision else ""
            log.info(f"{meta.name}/{split}: building from {meta.upstream}{pinned}")
            rows = self.build(split)
        elif revision is None:
            raise AidbError(f"source {meta.name} is cached: give a {DATA_REPO} revision")
        else:
            log.info(f"{meta.name}/{split}: loading from {DATA_REPO}@{revision}")
            file = f"data/{meta.name}/{split}.parquet"
            rows = load_dataset(DATA_REPO, data_files={split: file}, split=split, revision=revision)
        df = cast(pl.DataFrame, rows.to_polars())  # an iterator only when batched
        return Schema.conform(df, self.columns())
