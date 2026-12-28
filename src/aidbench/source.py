"""A source: an eval set built from its upstream into the row schema, and the tasks on it."""

import logging
from abc import ABC, abstractmethod
from difflib import SequenceMatcher

import polars as pl
from huggingface_hub import hf_hub_download
from pydantic import BaseModel

from aidbench.errors import AidbError
from aidbench.link import Link
from aidbench.schema import Schema
from aidbench.task import Task

log = logging.getLogger(__name__)


class Snapshot(BaseModel, frozen=True):
    """A published build: `<source>/<split>.parquet` in an HF dataset repo at a commit."""

    repo: str
    revision: str  # a commit sha, never a branch


class SourceMeta(BaseModel, frozen=True):
    name: str  # the key: in a sample id, a task's source, a command
    title: str = ""  # as its authors spell it: "APT-Eval"; empty: a page shows `name`
    description: str = ""  # one line
    upstream: list[str] = []  # the addresses `build` downloads from
    revision: str | None = None  # the upstream revision `build` pins
    license: str = ""
    citation: str = ""
    links: list[Link] = []  # its papers, code and project site
    splits: list[str]
    snapshot: Snapshot | None = None  # loaded from there when set; otherwise users build it


class Source(ABC):
    @abstractmethod
    def meta(self) -> SourceMeta: ...

    @abstractmethod
    def build(self, split: str) -> pl.DataFrame:
        """The split's rows from upstream, in the row schema."""

    @abstractmethod
    def tasks(self) -> list[Task]: ...

    def columns(self) -> pl.Schema:
        """The source's own columns, stored vendor verdicts (`<detector>_pred`) included."""
        return pl.Schema()

    def load(self, split: str) -> pl.DataFrame:
        """A split from the source's snapshot when it has one, else built."""
        meta = self.meta()
        if meta.snapshot is None:
            return self.built(split)
        self.check(split)
        snapshot = meta.snapshot
        log.info(f"{meta.name}/{split}: loading {snapshot.repo}@{snapshot.revision[:7]}")
        path = hf_hub_download(
            snapshot.repo,
            f"{meta.name}/{split}.parquet",
            repo_type="dataset",
            revision=snapshot.revision,
        )
        return Schema.rows(pl.read_parquet(path), self.columns())

    def built(self, split: str) -> pl.DataFrame:
        """A split built from upstream, whether the source has a snapshot or not."""
        meta = self.meta()
        self.check(split)
        pinned = f"@{meta.revision[:7]}" if meta.revision else ""
        origin = f" from {', '.join(meta.upstream)}{pinned}" if meta.upstream else ""
        log.info(f"{meta.name}/{split}: building{origin}")
        return Schema.rows(self.build(split), self.columns())

    @staticmethod
    def word_distance(source: str, text: str) -> float:
        """The share of words of a rewrite not kept from its `source`."""
        a, b = source.split(), text.split()
        same = sum(
            m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
        )
        return 1.0 - same / max(len(a), len(b), 1)

    @staticmethod
    def with_distance(rows: pl.DataFrame, source: str, text: str) -> pl.DataFrame:
        """`rows` plus `changed`: the word distance of `text` from `source` on edited rows."""
        measured = pl.struct(source, text).map_elements(
            lambda pair: Source.word_distance(pair[source], pair[text]), return_dtype=pl.Float64
        )
        has_source = (pl.col("cls") == "edited") & (pl.col(source).str.strip_chars() != "")
        indexed = rows.with_row_index("_row")
        edited = indexed.filter(has_source).select("_row", changed=measured)
        return indexed.join(edited, on="_row", how="left", maintain_order="left").drop("_row")

    def check(self, split: str) -> None:
        meta = self.meta()
        if split not in meta.splits:
            raise AidbError(f"source {meta.name} has no split {split!r}, only {meta.splits}")
