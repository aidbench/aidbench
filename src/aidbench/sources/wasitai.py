"""wasitai 2026-09: human, AI, AI-edited and humanized texts with three vendors' verdicts."""

from typing import cast

import polars as pl
from datasets import load_dataset

from aidbench.link import Link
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
            title="WasItAIGenerated AI-Text Detector Benchmark (September 2026)",
            description=(
                "Human, AI and humanized texts from a detector vendor, with ZeroGPT, Pangram and "
                "GPTZero verdicts"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="per row, see the license column",
            citation=CITATION,
            links=[
                Link(
                    kind="report",
                    url="https://www.wasitaigenerated.com/research/ai-detector-benchmark-pangram-gptzero-zerogpt-tropa-3-2026",
                    title="WasItAIGenerated, 2026",
                ),
                Link(
                    kind="code",
                    url="https://github.com/wasitaigenerated/ai-text-detection-benchmark",
                ),
            ],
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

    def build(self, split: str) -> pl.DataFrame:
        raw = load_dataset(REPO, data_files="data/benchmark.parquet", revision=REVISION)
        rows = cast(pl.DataFrame, raw["train"].to_polars())  # an iterator only when batched
        return self.parse(rows)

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
                lead=TprAtFpr(fpr=0.01),
                metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
                leaderboard="fpr1",
            )
        ]
