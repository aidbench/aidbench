"""AnagramBench: human originals from 47 corpora and 28 generators' outputs, labelled by clause."""

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "cal-data-audit/anagram-bench"
REVISION = "92f2d7972a526a57b6dfec5d74d4499d3f541993"  # tag 2026-11
CLASSES = {"AI": "generated", "Mixed": "edited", "Human": "edited"}
CONDITIONS = {
    "AI": "ai",
    "Mixed": "mixed",
    "Human": "light",
}  # light: an output its labels call human
CITATION = """@misc{sun2026anagram,
  title  = {Anagram: An Open-Source, Continually Updated Benchmark and Detector Family for
            Fine-Grained {AI} Text Detection},
  author = {Sun, Haoxiang and Finlayson, Matthew and Min, Sewon},
  year   = {2026},
  month  = dec,
  url    = {https://anagram.cal-data-audit.org/}
}"""
OWN = pl.Schema(
    {
        "corpus": pl.String,  # the public corpus of the human original
        "task": pl.String,  # `human_control` on human rows
        "seen_task": pl.Boolean,  # one of Anagram's 18 training tasks; null on human rows
        "ai_share": pl.Float64,  # of the characters, by the labels; assisted ones count half
    }
)


class AnagramBench(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="anagrambench",
            title="AnagramBench",
            description=(
                "English human texts and outputs of 28 LLMs, fully or partly AI-written, labelled "
                "by the share of AI text"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="noncommercial research terms per source corpus",
            citation=CITATION,
            links=[
                Link(
                    kind="report",
                    url="https://anagram.cal-data-audit.org/",
                    title="Sun et al., 2026",
                ),
                Link(kind="code", url="https://github.com/cal-data-audit/anagram"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        path = hf_hub_download(
            REPO, "data/test-2026-11.parquet", repo_type="dataset", revision=REVISION
        )
        return self.parse(pl.read_parquet(path))

    def parse(self, bench: pl.DataFrame) -> pl.DataFrame:
        original = pl.col("origin") == "original"
        cls = (
            pl.when(original)
            .then(pl.lit("human"))
            .otherwise(pl.col("verdict").replace_strict(CLASSES))
        )
        return bench.select(
            sample_id=pl.format("anagrambench:{}", "document_id"),
            doc_id=pl.format("anagrambench:{}", "group_id"),
            domain="domain",
            cls=cls,
            model=pl.when(original).then(pl.lit("")).otherwise(pl.col("generator").fill_null("")),
            condition=pl.when(original)
            .then(pl.lit("human"))
            .otherwise(pl.col("verdict").replace_strict(CONDITIONS)),
            words_changed=pl.when(cls == "generated")
            .then(1.0)
            .when(cls == "edited")
            .then("ai_share"),
            text="text",
            corpus="source_id",
            task="task",
            seen_task="seen_task",
            ai_share="ai_share",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="anagrambench",
                split="test",
                lead=TprAtFpr(fpr=0.01),
                metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
                leaderboard="fpr1",
                where=pl.col("condition") != "light",  # neither class
            )
        ]
