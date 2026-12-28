"""AI Humanizer Benchmark (UndetectedGPT's team): monthly AI texts and each humanizer's rewrite."""

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
from aidbench.metrics.bypass import Bypass
from aidbench.metrics.flagged import Flagged
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "ai-humanizer-benchmark/ai-humanizer-benchmark"
REVISION = "fcee4f43fa7a487b0ef165da038bc31f076a4875"
VENDORS = {"detector_pangram": "pangram_human", "detector_gptzero": "gptzero_human"}
CYCLE = "2026-12"
CITATION = """@misc{aihumanizerbenchmark2026,
  title  = {AI Humanizer Benchmark},
  author = {UndetectedGPT},
  year   = {2026},
  url    = {https://huggingface.co/datasets/ai-humanizer-benchmark/ai-humanizer-benchmark}
}"""
OWN = pl.Schema(
    {
        "cycle": pl.String,
        "pangram_human": pl.Float64,  # the vendor's stored human-likelihood of a rewrite
        "gptzero_human": pl.Float64,
    }
)


class AiHumanizerBench(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="aihumanizerbench",
            title="AI Humanizer Benchmark",
            description=(
                "Monthly AI-written texts and their rewrites by commercial humanizer tools, from "
                "the team behind UndetectedGPT"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="CC BY 4.0",
            citation=CITATION,
            links=[
                Link(
                    kind="code",
                    url="https://github.com/AIHumanizerBenchmark/AIHumanizerBenchmark",
                ),
                Link(kind="site", url="https://aihumanizerbenchmark.com"),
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
            for table in ["tests", "samples"]
        }
        return self.parse(**tables)

    def parse(self, tests: pl.DataFrame, samples: pl.DataFrame) -> pl.DataFrame:
        """A `source` row per sample and a row per completed rewrite, under the tool's slug."""
        doc = pl.format("{}:{}", "cycle", "sample_id")
        shared = {
            "doc_id": pl.format("aihumanizerbench:{}", doc),
            "domain": pl.col("category"),
            "cls": pl.lit("generated"),
            "model": pl.col("source_model").fill_null(""),
            "words_changed": pl.lit(1.0),
            "cycle": pl.col("cycle"),
        }
        done = (pl.col("status") == "ok") & (pl.col("output").str.strip_chars() != "")
        rewrites = tests.filter(done).select(
            sample_id=pl.format("aihumanizerbench:{}:{}", doc, "humanizer"),
            condition="humanizer",
            text="output",
            **shared,
            **{ours: pl.col(stored).cast(pl.Float64) for stored, ours in VENDORS.items()},
        )
        sources = samples.select(
            sample_id=pl.format("aihumanizerbench:{}", doc),
            condition=pl.lit("source"),
            text="text",
            **shared,
            **{ours: pl.lit(None, pl.Float64) for ours in VENDORS.values()},
        )
        return pl.concat([sources, rewrites])

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="aihumanizerbench",
                split="test",
                lead=Bypass(),
                metrics=[Flagged()],
                leaderboard="humanizer",
                where=(pl.col("cycle") == CYCLE) & (pl.col("condition") != "source"),
            )
        ]
