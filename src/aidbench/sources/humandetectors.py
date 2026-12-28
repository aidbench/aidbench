"""Human Detectors: 150 articles and their counterparts by five generation setups, with verdicts."""

import ast
import json

import polars as pl

from aidbench.github import GitHub
from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.schema import PANGRAM, Schema
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "jenna-russell/human_detectors"
REF = "afcf03d14d2da4a038d8d0fafa5ec779dd858181"
PATH = "human_detectors.json"
BINOCULARS = {"Most likely human-generated": "human", "Most likely AI-generated": "ai"}
EXPERT = {"Human-Generated": "human", "Machine-Generated": "ai"}
VERDICTS = [  # Pangram of January 2025, plain and humanizer-robust; the experts' majority vote
    "pangram",
    "pangram_humanizers",
    "gptzero",
    "binoculars_lowfpr",
    "binoculars_accuracy",
    "expert",
]
SCORES = ["pangram", "gptzero", "e5_lora", "radar"]
CITATION = """@inproceedings{russell2025human,
  title     = {People who frequently use {ChatGPT} for writing tasks are accurate and robust
               detectors of {AI}-generated text},
  author    = {Russell, Jenna and Karpinska, Marzena and Iyyer, Mohit},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational
               Linguistics (ACL)},
  year      = {2025}
}"""
OWN = pl.Schema(
    {
        **{f"{d}_pred": Schema.VERDICT for d in VERDICTS},
        **{f"{d}_score": pl.Float64 for d in SCORES},
    }
)


class HumanDetectors(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="humandetectors",
            title="Human Detectors",
            description=(
                "300 English nonfiction articles, half human, half from GPT-4o, Claude and "
                "o1-pro, some disguised"
            ),
            upstream=[f"https://github.com/{REPO}"],
            revision=REF,
            license="MIT",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://aclanthology.org/2025.acl-long.267/",
                    title="Russell et al., ACL 2025",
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
        articles = json.loads(GitHub(REPO, REF).raw(PATH))
        return self.parse(articles)

    def parse(self, articles: dict[str, dict]) -> pl.DataFrame:
        """Pangram and GPTZero responses are dict reprs; a human article names its pair's model."""
        rows = [
            {
                **article,
                "id": key,
                "pangram": ast.literal_eval(article["pangram"]),
                "pangram_humanizers": ast.literal_eval(article["pangram_humanizers"]),
                "gptzero": ast.literal_eval(article["gptzero"])["documents"][0],
            }
            for key, article in articles.items()
        ]
        human = pl.col("ground_truth") == "Human-written"
        return pl.json_normalize(rows, infer_schema_length=None).select(
            sample_id=pl.format("humandetectors:{}", "id"),
            doc_id=pl.format("humandetectors:{}:{}", "generation_model", "prompt_id"),
            domain="source",
            cls=pl.when(human).then(pl.lit("human")).otherwise(pl.lit("generated")),
            model=pl.when(human).then(pl.lit("")).otherwise("generation_model"),
            condition=pl.when(human).then(pl.lit("human")).otherwise("generation_model"),
            words_changed=pl.when(~human).then(1.0),
            text="article",
            pangram_pred=pl.col("pangram.prediction").replace_strict(PANGRAM),
            pangram_humanizers_pred=pl.col("pangram_humanizers.prediction").replace_strict(PANGRAM),
            gptzero_pred="gptzero.predicted_class",
            binoculars_lowfpr_pred=pl.col("binoculars_lowfpr").replace_strict(BINOCULARS),
            binoculars_accuracy_pred=pl.col("binoculars_accuracy").replace_strict(BINOCULARS),
            expert_pred=pl.col("expert_majority_vote").replace_strict(EXPERT),
            pangram_score=pl.col("pangram.ai_likelihood").cast(pl.Float64),
            gptzero_score=pl.col("gptzero.completely_generated_prob").cast(pl.Float64),
            e5_lora_score=pl.col("e5_lora").cast(pl.Float64),
            radar_score=pl.col("RADAR").cast(pl.Float64),
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="humandetectors",
                split="test",
                lead=TprAtFpr(fpr=0.05),  # 1% of 150 is one text
                metrics=[Auroc(), Flagged(), MacroF1()],
                leaderboard="fpr5",
            )
        ]
