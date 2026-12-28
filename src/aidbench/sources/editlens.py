"""EditLens (Pangram Labs, ICLR 2026): human, AI-edited and AI-generated texts."""

from typing import cast

import polars as pl
from datasets import load_dataset

from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.spearman import Spearman
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "pangram/editlens_iclr"
REVISION = "34ac1ade5a814c4cea098ef70328d92880d1f1c0"  # the published tables'; later ones drop rows
TASKS = {"editlens": "test", "editlens-enron": "test_enron", "editlens-llama": "test_llama"}
TEXT_TYPE = {"human_written": "human", "ai_edited": "edited", "ai_generated": "generated"}
CITATION = """@inproceedings{thai2026editlens,
  title     = {{EditLens}: Quantifying the Extent of {AI} Editing in Text},
  author    = {Thai, Katherine and Emi, Bradley and Masrour, Elyas and Iyyer, Mohit},
  booktitle = {International Conference on Learning Representations (ICLR)},
  pages     = {122997--123024},
  year      = {2026},
  eprint    = {2510.03154},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2510.03154}
}"""
OWN = pl.Schema(
    {
        "source_id": pl.String,
        "cosine_score": pl.Float64,  # the edit distance: 0 on humans, 1 on generated
        "soft_ngrams_score": pl.Float64,
    }
)


class EditLens(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="editlens",
            title="EditLens",
            description=(
                "Human, AI-edited and AI-generated English texts, each labelled with how much AI "
                "changed it"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="CC BY-NC-SA 4.0",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://proceedings.iclr.cc/paper_files/paper/2026/hash/c7d936e696f57468b6b80a7b1463178c-Abstract-Conference.html",
                    title="Thai et al., ICLR 2026",
                ),
                Link(kind="code", url="https://github.com/pangramlabs/EditLens"),
            ],
            splits=list(TASKS.values()),
            snapshot=Snapshot(
                repo="aidbench/data", revision="774453022d57ad082f6136fb2519904afee03ea9"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        raw = load_dataset(REPO, split=split, revision=REVISION).to_polars()
        return self.parse(cast(pl.DataFrame, raw))  # an iterator if batched

    def parse(self, df: pl.DataFrame) -> pl.DataFrame:
        """A row per text; `text_id` hashes the text, and a few texts carry two labels."""
        cls = pl.col("text_type").replace_strict(TEXT_TYPE)
        return df.with_row_index("row").select(
            sample_id=pl.format("editlens:{}", "row"),
            doc_id=pl.format("editlens:{}", "source_id"),
            domain=pl.col("source").cast(pl.String),
            cls=cls,
            model=pl.when(cls == "human").then(pl.lit("")).otherwise("model"),
            condition=cls,
            words_changed=pl.when(cls != "human").then("cosine_score"),
            text="text",
            **{c: c for c in OWN.names()},
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name=name,
                split=split,
                lead=TprAtFpr(fpr=0.01),
                metrics=[
                    TprAtFpr(fpr=0.05),
                    Auroc(),
                    Flagged(),
                    MacroF1(),
                    Spearman(readout="amount", target="cosine_score"),
                ],
                leaderboard="fpr1",
            )
            for name, split in TASKS.items()
        ]
