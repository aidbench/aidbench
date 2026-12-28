"""PeerReview (Saha et al., ICML 2026): PeerRead reviews, their LLM polishes, and LLM reviews."""

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "rounaksaha12/ai-in-peer-review"
REVISION = "3095e1f5b136ebd4cdffb113112336d3c94e4582"
FILES = [
    "easy-subset-consolidated.jsonl",  # two generators, one prompt per level
    "hard-subset-consolidated.jsonl",  # five generators, several prompts
    "human-reviews.jsonl",
    "post-humanization.jsonl",  # 2,000 reviews through Undetectable.AI
]
LEVELS = {  # H human, H-AI polished, AI-BP / AI-EP / AI-HI generated from a basic prompt, an
    # elaborate prompt or a human's key points
    "H": "human",
    "H-AI": "edited",
    "AI-BP": "generated",
    "AI-EP": "generated",
    "AI-HI": "generated",
    "AI-BP-humanized": "generated",
    "H-AI-humanized": "edited",
}
REVIEW = ["conference", "paper_number", "reviewer_id"]  # what an H-AI row polishes
CITATION = """@inproceedings{saha2026peerreview,
  title     = {Policies Permitting {LLM} Use for Polishing Peer Reviews Are Currently Not
               Enforceable},
  author    = {Saha, Rounak and Juneja, Gurusha and Chaudhuri, Dayita and Sajeevan, Naveeja and
               Shah, Nihar B. and Pruthi, Danish},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {106929--106954},
  year      = {2026},
  url       = {https://proceedings.mlr.press/v306/saha26b.html}
}"""
OWN = pl.Schema({"level": pl.String, "prompt_id": pl.String})


class PeerReview(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="peerreview",
            title="PeerReview",  # ours: the authors give the data no name
            description=(
                "Scientific peer reviews: human ones from PeerRead, LLM-polished, LLM-written "
                "and humanized versions"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="none stated",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://proceedings.mlr.press/v306/saha26b.html",
                    title="Saha et al., ICML 2026",
                ),
                Link(kind="code", url="https://github.com/FLAIR-IISc/ai-in-peer-review"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        easy, hard, human, humanized = (
            pl.read_ndjson(
                hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION),
                infer_schema_length=None,
            )
            for name in FILES
        )
        return self.parse(easy, hard, human, humanized)

    def parse(
        self, easy: pl.DataFrame, hard: pl.DataFrame, human: pl.DataFrame, humanized: pl.DataFrame
    ) -> pl.DataFrame:
        """The test partition, and every humanized review as GPTZero counts them."""
        originals = human.unique(subset=REVIEW, keep="first", maintain_order=True).select(
            *REVIEW, source="review_text"
        )  # a humanized review's original may sit in another partition
        humanized_level = pl.col("level").str.ends_with("-humanized")
        df = (
            pl.concat(
                [
                    easy.with_columns(subset=pl.lit("easy")),
                    hard.with_columns(subset=pl.lit("hard")),
                    human.with_columns(subset=pl.lit("")),
                    humanized.with_columns(subset=pl.lit("humanized")),
                ],
                how="diagonal_relaxed",
            )
            .filter((pl.col("split") == "test") | humanized_level)
            .with_columns(cls=pl.col("level").replace_strict(LEVELS))
            .join(originals, on=REVIEW, how="left", maintain_order="left")
        )
        cls = pl.col("cls")
        level = pl.col("level").str.strip_suffix("-humanized")
        return self.with_distance(df, "source", "review_text").select(
            sample_id=pl.format("peerreview:{}", "filepath"),
            doc_id=pl.format("peerreview:{}/{}", "conference", "paper_number"),
            domain="conference",
            cls=cls,
            model=pl.when(cls == "human").then(pl.lit("")).otherwise("generating_model"),
            condition=pl.when(cls == "human")
            .then(pl.lit("human"))
            .otherwise(pl.format("{}/{}", "subset", level)),
            words_changed=pl.when(cls == "generated").then(1.0).otherwise("changed"),
            text="review_text",
            level="level",
            prompt_id="prompt_id",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="peerreview",
                split="test",
                lead=TprAtFpr(fpr=0.01),
                metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
                leaderboard="fpr1",
            )
        ]
