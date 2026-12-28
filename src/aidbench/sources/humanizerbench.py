"""HumanizerBench (WriteHuman): monthly AI texts and each commercial humanizer's rewrite of them."""

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
from aidbench.metrics.bypass import Bypass
from aidbench.metrics.flagged import Flagged
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "HumanizerBench/humanizerbench"
REVISION = "e1ebecfcf6ab22b7865329a0d7bc9834aa633b1d"
VENDORS = {"pangram": "pangram_human", "gptzero": "gptzero_human"}
CYCLE = "December 2026"
CITATION = """@misc{humanizerbench2026,
  title  = {HumanizerBench: AI humanizer rankings and public audit record},
  author = {WriteHuman},
  year   = {2026},
  url    = {https://huggingface.co/datasets/HumanizerBench/humanizerbench}
}"""
OWN = pl.Schema(
    {
        "cycle": pl.String,
        "pangram_human": pl.Float64,  # the vendor's stored human-likelihood of a rewrite
        "gptzero_human": pl.Float64,
    }
)


class HumanizerBench(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="humanizerbench",
            title="HumanizerBench",
            description=(
                "Monthly AI-written texts and their rewrites by commercial humanizers, published "
                "by WriteHuman"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="CC BY 4.0",
            citation=CITATION,
            links=[
                Link(kind="code", url="https://github.com/HumanizerBench/humanizerbench"),
                Link(kind="site", url="https://humanizerbench.com"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        tables = {
            table: pl.read_ndjson(
                hf_hub_download(
                    REPO, f"flat/{table}.jsonl", repo_type="dataset", revision=REVISION
                ),
                infer_schema_length=None,
            )
            for table in ["tests", "samples", "detector_scores"]
        }
        return self.parse(**tables)

    def parse(
        self, tests: pl.DataFrame, samples: pl.DataFrame, detector_scores: pl.DataFrame
    ) -> pl.DataFrame:
        """A `source` row per sample and a row per completed rewrite, under the tool's slug."""
        samples = samples.select(
            doc="id",
            domain="category",
            model=pl.col("source_model_slug").fill_null(""),
            cycle="cycle",
            source="input_text",
        )
        verdicts = (
            detector_scores.filter(pl.col("detector_slug").is_in(list(VENDORS)))
            .pivot("detector_slug", index="test_id", values="raw_score")
            .rename(VENDORS)
        )
        done = (pl.col("status") == "complete") & (pl.col("output_text").str.strip_chars() != "")
        rewrites = (
            tests.filter(done)
            .join(verdicts, left_on="id", right_on="test_id", how="left", maintain_order="left")
            .select(
                *VENDORS.values(), doc="sample_id", condition="humanizer_slug", text="output_text"
            )
            .join(samples, on="doc", maintain_order="left")
            .with_columns(sample_id=pl.format("humanizerbench:{}:{}", "doc", "condition"))
        )
        sources = samples.with_columns(
            sample_id=pl.format("humanizerbench:{}", "doc"),
            condition=pl.lit("source"),
            text="source",
            **{c: pl.lit(None, pl.Float64) for c in VENDORS.values()},
        )
        return pl.concat([sources, rewrites], how="diagonal").select(
            "sample_id",
            doc_id=pl.format("humanizerbench:{}", "doc"),
            domain="domain",
            cls=pl.lit("generated"),
            model="model",
            condition="condition",
            words_changed=pl.lit(1.0),
            text="text",
            **{c: c for c in OWN.names()},
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="humanizerbench",
                split="test",
                lead=Bypass(),
                metrics=[Flagged()],
                leaderboard="humanizer",
                where=(pl.col("cycle") == CYCLE) & (pl.col("condition") != "source"),
            )
        ]
