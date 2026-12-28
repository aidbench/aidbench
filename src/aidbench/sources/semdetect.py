"""Sem-Detect: ICLR and NeurIPS 2021-22 reviews, LLM reviews, and LLM refinements of the humans'."""

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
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
  title     = {{Sem-Detect}: Semantic Level Detection of {AI} Generated Peer-Reviews},
  author    = {Duarte, Andr{\\'e} V. and Tufts, Brian and Oke, Aditya and Fang, Fei and
               Oliveira, Arlindo L. and Li, Lei},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {27089--27119},
  year      = {2026},
  url       = {https://proceedings.mlr.press/v306/duarte26a.html}
}"""


class SemDetect(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="semdetect",
            title="Sem-Detect",
            description=(
                "Human, LLM-written and LLM-refined peer reviews of ICLR and NeurIPS 2021-22 papers"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="none stated",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://proceedings.mlr.press/v306/duarte26a.html",
                    title="Duarte et al., ICML 2026",
                ),
                Link(kind="code", url="https://github.com/avduarte333/Sem-Detect"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def build(self, split: str) -> pl.DataFrame:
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
        return self.parse(reviews)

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
                lead=TprAtFpr(fpr=0.01),
                metrics=[
                    TprAtFpr(fpr=0.05),
                    Auroc(),
                    TprAtFpr(fpr=0.001),  # the paper's; on 610 humans, no false positive
                    Flagged(),
                    MacroF1(),
                ],
                leaderboard="fpr1",
            )
        ]
