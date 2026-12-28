"""Epoch AI: pre-2022 human passages and three models' passages, with three vendors' verdicts."""

import io

import polars as pl

from aidbench.github import GitHub
from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.schema import Schema
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "jaeholee-brown/ai-text-detectors"
REF = "3f5ed200e212ef5ca957b6f5675d99ed29ff3c3c"
TABLE = "results/all_detectors.csv"  # a row per passage: its file, condition and verdicts
MODELS = {  # the table's `unit` of a generated passage -> model, as its config.yaml names them
    "claude": "claude-opus-4-8",
    "gpt": "gpt-5.5",
    "gemini": "gemini-3.1-pro-preview",
}
SCORES = {  # vendor -> its score column; Pangram 3.3.2
    "pangram": "pangram_fraction_ai",
    "gptzero": "gptzero_p_ai",
    "originality": "originality_ai_score",
}
CITATION = """@misc{epoch2026aidetectorsfalsenegatives,
  title  = {{AI} detectors rarely flag human writing, but sometimes miss {AI} text imitating
            real authors},
  author = {Lee, Jaeho},
  year   = {2026},
  month  = jul,
  howpublished = {Epoch AI Data Insight},
  url    = {https://epoch.ai/data-insights/ai-detectors-false-negatives}
}"""
OWN = pl.Schema(
    {
        **{f"{d}_pred": Schema.VERDICT for d in SCORES},
        **{f"{d}_score": pl.Float64 for d in SCORES},
    }
)


class EpochAi(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="epochai",
            title="EpochAI",  # ours: the authors give the data no name
            description=(
                "500-word passages: pre-ChatGPT blogs, fiction and science, plus plain and "
                "style-imitation text from 3 models"
            ),
            upstream=[f"https://github.com/{REPO}"],
            revision=REF,
            license="none stated",
            citation=CITATION,
            links=[
                Link(
                    kind="report",
                    url="https://epoch.ai/data-insights/ai-detectors-false-negatives",
                    title="Lee, Epoch AI 2026",
                )
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        files = GitHub(REPO, REF).tarball()
        table = pl.read_csv(io.BytesIO(files[TABLE]), infer_schema_length=None)
        texts = [files[path].decode("utf-8") for path in table["file"]]
        return self.parse(table, texts)

    def parse(self, table: pl.DataFrame, texts: list[str]) -> pl.DataFrame:
        """A generated passage is a basic prompt or a style imitation of one author's."""
        human = pl.col("condition") == "human"
        return table.select(
            sample_id=pl.format("epochai:{}", pl.col("file").str.strip_suffix(".txt")),
            doc_id=pl.format("epochai:{}/{}", "genre", "author_key"),
            domain="genre",
            cls=pl.when(human).then(pl.lit("human")).otherwise(pl.lit("generated")),
            model=pl.col("unit").replace_strict(MODELS, default=""),  # a human unit is the author
            condition="condition",
            words_changed=pl.when(~human).then(1.0),
            text=pl.Series(texts),
            **{f"{d}_pred": pl.col(f"{d}_pred").str.to_lowercase() for d in SCORES},
            **{f"{d}_score": pl.col(column).cast(pl.Float64) for d, column in SCORES.items()},
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="epochai",
                split="test",
                lead=TprAtFpr(fpr=0.01),
                metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
                leaderboard="fpr1",
            )
        ]
