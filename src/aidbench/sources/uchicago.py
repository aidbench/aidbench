"""Jabarian & Imas: human passages, four models' counterparts and their StealthGPT rewrites."""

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

REPO = "brianjabarian/DetectionAI"
REF = "5610637e3df52e107e642ed151e7f842b15f79d2"
STANDARD = (
    "all_json/100_ai_generated_text_and_detector_result_files/"
    "generated_output_{model}_all_detectors.json"
)
HUMANIZER = (
    "all_json/100_stealth_generated_text_and_detector_result_files/"
    "generated_output_{model}_stealthgpt_all_detectors.json"
)
MODELS = [
    "claude-opus-4-20250514",
    "claude-sonnet-4-20250514",
    "gemini-2.0-flash",
    "gpt-4.1-2025-04-14",
]
SHORT_WORDS = 50  # the Pangram 4 report's short split
STORED = pl.Struct(  # what `verdict` reads from a text's stored detector outputs
    {
        "pangram": pl.String,
        "pangram_score": pl.Float64,
        "originality": pl.Int64,
        "originality_score": pl.Float64,
        "gptzero_score": pl.Float64,
    }
)
CITATION = """@techreport{jabarian2025artificial,
  title       = {Artificial Writing and Automated Detection},
  author      = {Jabarian, Brian and Imas, Alex},
  institution = {National Bureau of Economic Research},
  type        = {NBER Working Paper},
  year        = {2025}
}"""
OWN = pl.Schema(
    {
        "length": pl.String,  # `short` under 50 words, for a passage and its counterparts
        "pangram_pred": Schema.VERDICT,
        "pangram_score": pl.Float64,
        "originality_pred": Schema.VERDICT,
        "originality_score": pl.Float64,
        "gptzero_pred": Schema.VERDICT,
        "gptzero_score": pl.Float64,
    }
)


class UChicago(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="uchicago",
            title="UChicago",  # ours: the authors give the data no name
            description=(
                "Pre-2020 passages in six genres, LLM texts written on their topics, and "
                "StealthGPT rewrites of those"
            ),
            upstream=[f"https://github.com/{REPO}"],
            revision=REF,
            license="MIT",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://www.nber.org/papers/w34223",
                    title="Jabarian & Imas, NBER 2025",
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
        repo = GitHub(REPO, REF)
        standard, humanizer = (
            {m: json.loads(repo.raw(path.format(model=m))) for m in MODELS}
            for path in (STANDARD, HUMANIZER)
        )
        return self.parse(standard, humanizer)

    def parse(
        self, standard: dict[str, list[dict]], humanizer: dict[str, list[dict]]
    ) -> pl.DataFrame:
        """Each model's file repeats the humans in its own order: a passage is one row, by text."""
        generated = self.texts(standard, "standard", "ai_generated")
        rewrites = self.texts(humanizer, "humanizer", "stealthgpt_rephrased")
        docs = generated.unique("passage", keep="first", maintain_order=True)
        humans = docs.select(
            "passage",
            "genre",
            condition=pl.lit("human"),
            model=pl.lit(""),
            text="passage",
            verdict="human",
            order="order",
        )
        df = (
            pl.concat([humans, generated.drop("human")], how="diagonal")
            .sort("order", maintain_order=True)
            .vstack(rewrites.select(humans.columns))
            .join(
                docs.select("passage").with_row_index("doc"),
                on="passage",
                how="left",
                maintain_order="left",
            )
            .unnest("verdict")
        )
        human = pl.col("condition") == "human"
        words = pl.col("passage").str.count_matches(r"\S+")
        return df.select(
            sample_id=pl.when(human)
            .then(pl.format("uchicago:{}", "doc"))
            .otherwise(pl.format("uchicago:{}:{}:{}", "doc", "model", "condition")),
            doc_id=pl.format("uchicago:{}", "doc"),
            domain="genre",
            cls=pl.when(human).then(pl.lit("human")).otherwise(pl.lit("generated")),
            model="model",
            condition="condition",
            words_changed=pl.when(~human).then(1.0),
            text="text",
            length=pl.when(words < SHORT_WORDS).then(pl.lit("short")).otherwise(pl.lit("long")),
            pangram_pred=pl.col("pangram").replace_strict(PANGRAM),
            pangram_score="pangram_score",
            # Originality.ai gives a class, GPTZero a probability, cut at the report's 0.5
            originality_pred=pl.when(pl.col("originality") == 1)
            .then(pl.lit("ai"))
            .when(pl.col("originality").is_not_null())
            .then(pl.lit("human")),
            originality_score="originality_score",
            gptzero_pred=pl.when(pl.col("gptzero_score") >= 0.5)
            .then(pl.lit("ai"))
            .when(pl.col("gptzero_score").is_not_null())
            .then(pl.lit("human")),
            gptzero_score="gptzero_score",
        )

    def texts(self, files: dict[str, list[dict]], condition: str, field: str) -> pl.DataFrame:
        """A row per passage and model: its `field` text, and the stored outputs for it and for
        the human passage."""
        rows = [
            {
                "passage": p["text"],
                "genre": p["genre"],
                "condition": condition,
                "model": model,
                "text": p[field][model],
                "verdict": self.verdict(p["ai_verdicts"][model]),
                "human": self.verdict(p["human_verdict"]),
            }
            for model, passages in files.items()
            for p in passages
        ]
        stored = {"verdict": STORED, "human": STORED}
        return pl.DataFrame(rows, schema_overrides=stored, strict=False).with_row_index("order")

    @staticmethod
    def verdict(stored: dict) -> dict:
        """The fields read from a text's stored outputs; an API error leaves them empty."""
        pangram, originality = stored["pengram"], stored["originality"]  # sic
        return {
            "pangram": pangram.get("prediction"),
            "pangram_score": pangram.get("ai_likelihood") if "prediction" in pangram else None,
            "originality": originality.get("classification", {}).get("AI"),
            "originality_score": originality["confidence"]["AI"]
            if "classification" in originality
            else None,
            "gptzero_score": stored["gptzero"].get("average_generated_prob"),
        }

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="uchicago",
                split="test",
                lead=TprAtFpr(fpr=0.01),
                metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
                leaderboard="fpr1",
            )
        ]
