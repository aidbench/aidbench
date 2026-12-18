"""wasitai 2026-09: human, AI, AI-edited and humanized texts with three vendors' verdicts."""

from typing import cast

import polars as pl
from datasets import Dataset, load_dataset

from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.schema import Schema
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "wasitaigeneratedcom/ai-detector-benchmark-2026-09"
REVISION = "aa4757f4b151606382161fb57f37484a22d8a8a7"
CLASSES = {"human": "human", "ai": "generated", "humanized": "generated", "ai_edited": "edited"}
DETECTORS = ["zerogpt", "pangram", "gptzero"]  # verdicts from their public apps, 2026-09-24/25
CITATION = """@misc{wasitaigenerated2026benchmark,
  title  = {WasItAIGenerated AI-Text Detector Benchmark (September 2026)},
  author = {WasItAIGenerated},
  year   = {2026},
  url    = {https://huggingface.co/datasets/wasitaigeneratedcom/ai-detector-benchmark-2026-09}
}"""


class WasItAi(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="wasitai",
            description="Texts from 66 generators and 7 humanizers with three vendors' verdicts",
            upstream=REPO,
            revision=REVISION,
            license="per row, see the license column",
            citation=CITATION,
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="5ee5042b5aa79fdfd8a8681d69300f0b70d34749"
            ),
        )

    def columns(self) -> pl.Schema:
        return pl.Schema(
            {
                "humanizer": pl.String,
                "license": pl.String,
                **{f"{d}_pred": Schema.VERDICT for d in DETECTORS},
            }
        )

    def build(self, split: str) -> Dataset:
        raw = load_dataset(REPO, data_files="data/benchmark.parquet", revision=REVISION)
        rows = cast(pl.DataFrame, raw["train"].to_polars())  # an iterator only when batched
        return Dataset.from_polars(self.parse(rows))

    def parse(self, rows: pl.DataFrame) -> pl.DataFrame:
        """English rows whose text the set redistributes; `condition` is the set's label."""
        kept = rows.filter(pl.col("text_available") & (pl.col("lang") == "en"))
        cls = pl.col("label").replace_strict(CLASSES)
        generator = pl.col("generator").fill_null("")
        return kept.select(
            sample_id=pl.format("wasitai:{}", "id"),
            doc_id=pl.format("wasitai:{}", "id"),
            domain="group",
            cls=cls,
            model=pl.when(cls == "human").then(pl.lit("")).otherwise(generator),
            condition="label",
            words_changed=pl.when(cls == "generated").then(1.0),
            text="text",
            humanizer="humanizer",
            license="text_license",
            **{f"{d}_pred": f"{d}_label" for d in DETECTORS},
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="wasitai",
                split="test",
                lead=Auroc(),
                metrics=[TprAtFpr(fpr=0.01), Flagged(), MacroF1()],
            )
        ]
