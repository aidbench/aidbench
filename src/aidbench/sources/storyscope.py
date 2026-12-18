"""StoryScope: stories five LLMs wrote from the prompts of published short stories."""

import polars as pl
from datasets import Dataset
from huggingface_hub import hf_hub_download

from aidbench.metrics.flagged import Flagged
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "jjrussell10/storyscope"
REVISION = "befcb672d8b2c8d42a952fa6e40aa723290ff4ea"
GENERATORS = {  # column -> model, as the card names them
    "story_gpt": "gpt-5.4",
    "story_deepseek": "deepseek-v3.2",
    "story_kimi": "kimi-k2.5",
    "story_gemini": "gemini-3-flash",
    "story_claude": "claude-sonnet-4.6",
}
MIN_WORDS = 50  # as IdeaLens counts them
CITATION = """@misc{russell2026storyscope,
  title  = {StoryScope},
  author = {Russell and others},
  year   = {2026},
  url    = {https://huggingface.co/datasets/jjrussell10/storyscope}
}"""


class StoryScope(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="storyscope",
            description="Stories by five LLMs from 1,384 prompts; the human stories are withheld",
            upstream=REPO,
            revision=REVISION,
            license="MIT",
            citation=CITATION,
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def build(self, split: str) -> Dataset:
        path = hf_hub_download(REPO, "stories_test.parquet", repo_type="dataset", revision=REVISION)
        return Dataset.from_polars(self.parse(pl.read_parquet(path)))

    def parse(self, prompts: pl.DataFrame) -> pl.DataFrame:
        """A row per prompt and a column per generator, unpivoted."""
        stories = prompts.unpivot(
            on=list(GENERATORS), index="prompt_id", variable_name="column", value_name="text"
        ).filter(pl.col("text").str.count_matches(r"\S+") >= MIN_WORDS)
        model = pl.col("column").replace_strict(GENERATORS)
        return stories.select(
            sample_id=pl.format("storyscope:{}:{}", "prompt_id", model),
            doc_id=pl.format("storyscope:{}", "prompt_id"),
            domain=pl.lit("fiction"),
            cls=pl.lit("generated"),
            model=model,
            condition=model,
            words_changed=pl.lit(1.0),
            text="text",
        )

    def tasks(self) -> list[Task]:
        return [Task(name="storyscope", split="test", lead=Flagged(), metrics=[])]
