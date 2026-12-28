"""Beemo: No Robots prompts with the human answer, an LLM answer, and its expert and LLM edits."""

import ast

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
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
CITATION = """@inproceedings{artemova-etal-2025-beemo,
  title     = {Beemo: Benchmark of Expert-edited Machine-generated Outputs},
  author    = {Artemova, Ekaterina and Lucas, Jason S and Venkatraman, Saranya and
               Lee, Jooyoung and Tilga, Sergei and Uchendu, Adaku and Mikhailov, Vladislav},
  booktitle = {Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the
               Association for Computational Linguistics: Human Language Technologies
               (Volume 1: Long Papers)},
  year      = {2025},
  address   = {Albuquerque, New Mexico},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.naacl-long.357/},
  doi       = {10.18653/v1/2025.naacl-long.357},
  pages     = {6992--7018}
}"""


class Beemo(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="beemo",
            title="Beemo",
            description=(
                "Human and LLM answers to No Robots prompts, plus expert and LLM edits of the "
                "LLM answers"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="MIT (HF card); prompts and human answers CC BY-NC 4.0",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://aclanthology.org/2025.naacl-long.357/",
                    title="Artemova et al., NAACL 2025",
                ),
                Link(kind="code", url="https://github.com/Toloka/beemo"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def build(self, split: str) -> pl.DataFrame:
        path = hf_hub_download(
            REPO, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=REVISION
        )
        return self.parse(pl.read_parquet(path))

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
                lead=TprAtFpr(fpr=0.01),
                metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
                # off it: six of ten strong detectors flag 15% of its humans, crowd answers of
                # 2023, so neither a 1% nor a 5% cut on them holds
                leaderboard=None,
            )
        ]
