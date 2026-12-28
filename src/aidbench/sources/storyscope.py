"""StoryScope: stories five LLMs wrote from the prompts of published short stories."""

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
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
CITATION = """@inproceedings{russell2026storyscope,
  title     = {{StoryScope}: Investigating idiosyncrasies in {AI} fiction},
  author    = {Russell, Jenna and Rajendhran, Rishanth and Pham, Chau Minh and Iyyer, Mohit and
               Wieting, John},
  booktitle = {Conference on Language Modeling (COLM)},
  pages     = {17703--17732},
  year      = {2026},
  eprint    = {2604.03136},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2604.03136}
}"""


class StoryScope(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="storyscope",
            title="StoryScope",
            description=(
                "Long stories by five LLMs, written from prompts inferred from published short "
                "fiction; no human texts"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="MIT",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://proceedings.colm.cc/paper_files/paper/2026/hash/afb715947210f5656cbe8917fb8a55ce-Abstract-Conference.html",
                    title="Russell et al., COLM 2026",
                ),
                Link(kind="code", url="https://github.com/jenna-russell/storyscope"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def build(self, split: str) -> pl.DataFrame:
        path = hf_hub_download(REPO, "stories_test.parquet", repo_type="dataset", revision=REVISION)
        return self.parse(pl.read_parquet(path))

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
        return [Task(name="storyscope", split="test", lead=Flagged(), metrics=[], leaderboard="ai")]
