"""MAABench: texts by twenty versions of five model families, all written from the same seeds."""

from typing import cast

import polars as pl
from datasets import load_dataset

from aidbench.link import Link
from aidbench.metrics.flagged import Flagged
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "ming9999/maabench"
REVISION = "1d92517f263cf56a75424fd4bcdae504dd9a7770"
FILES = ["id", "domain", "version", "joint"]  # training versions, new domains, later versions, both
CITATION = """@misc{ko2026maabench,
  title  = {Who's Behind the Text? Robust Model Authorship Attribution},
  author = {Ko, Minseok and Lee, Hyunseok and Song, Woomin and Kim, Beomjun and Shin, Jinwoo and
            Kim, Kunwoong},
  year   = {2026},
  eprint = {2610.19583},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2610.19583}
}"""


class MaaBench(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="maabench",
            title="MAABench",
            description=(
                "LLM texts of 81-242 words by 20 versions of GPT, Claude, Gemini, Mistral and "
                "Llama, across six domains"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="CC BY-NC 4.0",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2610.19583",
                    title="Ko et al., 2026",
                ),
                Link(kind="code", url="https://github.com/komseok0109/ATLAS"),
                Link(kind="site", url="https://komseok0109.github.io/ATLAS/"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="774453022d57ad082f6136fb2519904afee03ea9"
            ),
        )

    def build(self, split: str) -> pl.DataFrame:
        files = {
            file: cast(pl.DataFrame, load_dataset(REPO, split=file, revision=REVISION).to_polars())
            for file in FILES  # an iterator only when batched
        }
        return self.parse(files)

    def parse(self, files: dict[str, pl.DataFrame]) -> pl.DataFrame:
        """The test rows of every file; `condition` is the file, `doc_id` the seed."""
        rows = pl.concat(
            [df.with_columns(condition=pl.lit(file)) for file, df in files.items()],
            how="diagonal_relaxed",
        )
        return rows.filter(pl.col("split") == "test").select(
            sample_id=pl.format("maabench:{}", "id"),
            doc_id=pl.format("maabench:{}", "seed_id"),
            domain="domain",
            cls=pl.lit("generated"),
            model="model",
            condition="condition",
            words_changed=pl.lit(1.0),
            text="text",
        )

    def tasks(self) -> list[Task]:
        return [Task(name="maabench", split="test", lead=Flagged(), metrics=[], leaderboard="ai")]
