"""GRiD: top pre-2022 Reddit answers and GPT-3.5 answers to the same posts, at most 100 tokens."""

import io

import polars as pl
from datasets import Dataset

from aidbench.github import GitHub
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "madlab-ucr/GriD"
REF = "f899c0e90a64f725ade33696bff900bb76d8ea5a"
PATH = "reddit_datasets/reddit_filtered_dataset.csv"
CITATION = """@inproceedings{qazi2024grid,
  title     = {{GPT}-generated Text Detection: Benchmark Dataset and Tensor-based Detection
               Method},
  author    = {Qazi, Zubair and others},
  booktitle = {Companion Proceedings of the ACM Web Conference 2024},
  year      = {2024}
}"""


class Grid(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="grid",
            description="Reddit answers and GPT-3.5 answers to the same post titles",
            upstream=f"github.com/{REPO}",
            revision=REF,
            license="none stated",
            citation=CITATION,
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def build(self, split: str) -> Dataset:
        raw = GitHub(REPO, REF).raw(PATH)
        return Dataset.from_polars(self.parse(pl.read_csv(io.BytesIO(raw))))

    def parse(self, answers: pl.DataFrame) -> pl.DataFrame:
        """All rows, as GPTZero counts them: no split, no ids, and 24 repeated human answers."""
        ai = pl.col("Labels") == 1
        row = pl.format("grid:{}", "row")
        return answers.with_row_index("row").select(
            sample_id=row,
            doc_id=row,
            domain=pl.lit("reddit"),
            cls=pl.when(ai).then(pl.lit("generated")).otherwise(pl.lit("human")),
            model=pl.when(ai).then(pl.lit("gpt-3.5-turbo")).otherwise(pl.lit("")),
            condition=pl.when(ai).then(pl.lit("ai")).otherwise(pl.lit("human")),
            words_changed=pl.when(ai).then(1.0),
            text="Data",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="grid",
                split="test",
                lead=Auroc(),
                metrics=[TprAtFpr(fpr=0.01), Flagged(), MacroF1()],
            )
        ]
