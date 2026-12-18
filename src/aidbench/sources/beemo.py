"""Beemo: No Robots prompts with the human answer, an LLM answer, and its expert and LLM edits."""

import ast

import polars as pl
from datasets import Dataset
from huggingface_hub import hf_hub_download

from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "toloka/beemo"
REVISION = "9c014107fe9b85c4c784c1ce3a43b0b7b0a6d162"
EDITORS = {"llama-3.1-70b_edits": "llama-3.1-70b", "gpt-4o_edits": "gpt-4o"}
PROMPTS = ["P1", "P2", "P3"]
CITATION = """@article{artemova2024beemo,
  title   = {Beemo: Benchmark of Expert-edited Machine-generated Outputs},
  author  = {Artemova, Ekaterina and Lucas, Jason and Venkatraman, Saranya and Lee, Jooyoung and
             Tilga, Sergei and Uchendu, Adaku and Mikhailov, Vladislav},
  journal = {arXiv preprint arXiv:2411.04032},
  year    = {2024}
}"""


class Beemo(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="beemo",
            description="2,187 prompts: human and LLM answers, expert edits, LLM edits",
            upstream=REPO,
            revision=REVISION,
            license="MIT (HF card); prompts and human answers CC BY-NC 4.0",
            citation=CITATION,
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def build(self, split: str) -> Dataset:
        path = hf_hub_download(
            REPO, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=REVISION
        )
        return Dataset.from_polars(self.parse(pl.read_parquet(path)))

    def parse(self, prompts: pl.DataFrame) -> pl.DataFrame:
        """A row per answer: an expert edit is `edited`, an LLM's edit `generated`."""
        kept = pl.struct("model_output", "human_edits").map_elements(
            lambda pair: 1.0 - self.word_distance(pair["model_output"], pair["human_edits"]),
            return_dtype=pl.Float64,
        )  # the share of the LLM answer an expert edit keeps: its AI share
        base = ["id", "category"]
        parts = [
            prompts.select(*base, kind=pl.lit("human"), text="human_output", by=pl.lit("")),
            prompts.select(*base, kind=pl.lit("machine"), text="model_output", by="model"),
            prompts.select(
                *base, kind=pl.lit("expert_edited"), text="human_edits", by="model", changed=kept
            ),
        ]
        for column, editor in EDITORS.items():
            edits = pl.col(column).map_elements(  # the repr of a list of {prompt: text}
                lambda s: {k: v for d in ast.literal_eval(s) for k, v in d.items()},
                return_dtype=pl.Struct(dict.fromkeys(PROMPTS, pl.String)),
            )
            parts += [
                prompts.select(
                    *base,
                    kind=pl.lit(f"{editor}_edited/{prompt}"),
                    text=edits.struct.field(prompt),
                    by=pl.lit(editor),
                )
                for prompt in PROMPTS
            ]
        df = pl.concat(parts, how="diagonal")
        kind = pl.col("kind").str.split("/").list.first()
        cls = (
            pl.when(kind == "human")
            .then(pl.lit("human"))
            .when(kind == "expert_edited")
            .then(pl.lit("edited"))
            .otherwise(pl.lit("generated"))
        )
        return df.select(
            sample_id=pl.format("beemo:{}:{}", "id", "kind"),
            doc_id=pl.format("beemo:{}", "id"),
            domain="category",
            cls=cls,
            model="by",
            condition=kind,
            words_changed=pl.when(cls == "generated").then(1.0).otherwise("changed"),
            text="text",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="beemo",
                split="test",
                lead=Auroc(),
                metrics=[TprAtFpr(fpr=0.01), Flagged(), MacroF1()],
            )
        ]
