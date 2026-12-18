"""Sem-Detect: ICLR and NeurIPS 2021-22 reviews, LLM reviews, and LLM refinements of the humans'."""

import polars as pl
from datasets import Dataset
from huggingface_hub import hf_hub_download

from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "Sem-Detect/ML_Conferences-Peer-Reviews"
REVISION = "18b74b551670bff6b04e57570232a1694997863b"
VENUES = ["iclr_2021", "iclr_2022", "neurips_2021", "neurips_2022"]
CLASSES = {"human": "human", "ai": "generated", "rewrite": "edited"}
CONDITIONS = {"human": "human", "ai": "ai", "rewrite": "ai_refined"}
PAPER = ["conference", "year", "paper_id"]
CITATION = """@inproceedings{duarte2026semdetect,
  title     = {Sem-Detect},
  author    = {Duarte and others},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026}
}"""


class SemDetect(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="semdetect",
            description="ML conference reviews, LLM reviews at the human score, LLM refinements",
            upstream=REPO,
            revision=REVISION,
            license="none stated",
            citation=CITATION,
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def build(self, split: str) -> Dataset:
        reviews = pl.concat(
            pl.read_parquet(
                hf_hub_download(
                    REPO,
                    f"reviews/{venue}-00000-of-00001.parquet",
                    repo_type="dataset",
                    revision=REVISION,
                )
            )
            for venue in VENUES
        )
        return Dataset.from_polars(self.parse(reviews))

    def parse(self, reviews: pl.DataFrame) -> pl.DataFrame:
        """The released test partition; one NeurIPS 2021 paper is stored twice and kept twice."""
        df = reviews.filter(pl.col("split") == "test").with_columns(
            cls=pl.col("class").replace_strict(CLASSES)
        )
        originals = (  # a refinement names its human review by `og_review_id`
            df.filter(pl.col("cls") == "human")
            .unique(subset=[*PAPER, "review_id"], keep="first", maintain_order=True)
            .select(*PAPER, og_review_id="review_id", source="clean_review")
        )
        df = df.join(originals, on=[*PAPER, "og_review_id"], how="left", maintain_order="left")
        df = df.with_columns(pl.col("source").fill_null("")).with_row_index("row")
        venue = pl.format("{}_{}", "conference", "year")
        cls = pl.col("cls")
        return self.with_distance(df, "source", "clean_review").select(
            sample_id=pl.format("semdetect:{}:{}", venue, "row"),
            doc_id=pl.format("semdetect:{}:{}", venue, "paper_id"),
            domain=venue,
            cls=cls,
            model=pl.when(cls == "human").then(pl.lit("")).otherwise("author"),
            condition=pl.col("class").replace_strict(CONDITIONS),
            words_changed=pl.when(cls == "generated").then(1.0).otherwise("changed"),
            text="clean_review",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="semdetect",
                split="test",
                lead=Auroc(),
                metrics=[
                    TprAtFpr(fpr=0.01),
                    TprAtFpr(fpr=0.001),  # the paper's; on 610 humans, no false positive
                    Flagged(),
                    MacroF1(),
                ],
            )
        ]
