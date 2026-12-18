"""MELD-eval: RAID human seeds rewritten by four chat models, clean and attacked."""

import polars as pl
from datasets import Dataset
from huggingface_hub import hf_hub_download

from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "odeveloper/meld-eval"  # an unmodified mirror of anon-review-meld-2026/meld-eval@4c80f0f
REVISION = "b0c10f3bdf7737aae2b61f6d0332f47c291a1319"
CITATION = """@misc{li2026meld,
  title  = {MELD-eval},
  author = {Li and others},
  year   = {2026},
  eprint = {2605.06903},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2605.06903}
}"""


class MeldEval(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="meldeval",
            description="RAID human seeds and four chat models' texts, clean and under six attacks",
            upstream=REPO,
            revision=REVISION,
            license="CC BY 4.0",
            citation=CITATION,
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return pl.Schema({"attack": pl.String})  # `none` or the RAID attack on an AI text

    def build(self, split: str) -> Dataset:
        path = hf_hub_download(REPO, "meld_eval.jsonl", repo_type="dataset", revision=REVISION)
        return Dataset.from_polars(self.parse(pl.read_ndjson(path)))  # ~1 GB, read into memory

    def parse(self, df: pl.DataFrame) -> pl.DataFrame:
        """A seed and its AI texts share a doc; an AI row's condition is its model."""
        human = pl.col("label") == 0
        return df.select(
            sample_id=pl.format("meldeval:{}", "id"),
            doc_id=pl.format("meldeval:{}", "prompt_id"),
            domain="domain",
            cls=pl.when(human).then(pl.lit("human")).otherwise(pl.lit("generated")),
            model=pl.when(human).then(pl.lit("")).otherwise("generator"),
            condition=pl.when(human).then(pl.lit("human")).otherwise("generator"),
            words_changed=pl.when(~human).then(1.0),
            text="text",
            attack="attack",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="meldeval",
                split="test",
                lead=Auroc(),
                metrics=[TprAtFpr(fpr=0.01), Flagged(), MacroF1()],
            )
        ]
