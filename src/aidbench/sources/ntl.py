"""The Name That LLM Open Pool: one-paragraph answers to short prompts by 18 models of six labs."""

import io
import logging
import zipfile

import polars as pl

from aidbench.download import Download
from aidbench.link import Link
from aidbench.metrics.flagged import Flagged
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

DATASET = "crtproduction/name-that-llm-open-pool"  # on Kaggle
VERSION = 18
FILE = "ntl_open_pool.parquet"
COLUMNS = [
    "id",
    "text",
    "model",
    "prompt_canon",
    "source_dataset",
    "gen_reasoning",
    "flag_kb_proxy",
]
EDITED = [  # contributed datasets that changed the words of an answer
    "adurey/ntl-proxy-gen-20261031",  # em dashes to commas
    "bingli283/ntl-gen-pilot-v1",  # paragraphs dropped
    "drjcfmd/ntl-generated-v2",  # a heading line stripped
]
CITATION = """@misc{ntl2026openpool,
  title  = {Name That {LLM} Open Pool},
  author = {crtproduction},
  year   = {2026},
  url    = {https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool}
}"""
log = logging.getLogger(__name__)


class Ntl(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="ntl",
            title="Name That LLM Open Pool",
            description=(
                "Short AI-written passages by 18 models from six labs, pooled by entrants in "
                "Kaggle's Name That LLM contest"
            ),
            upstream=[f"https://www.kaggle.com/datasets/{DATASET}"],
            revision=str(VERSION),
            license="CC BY-SA 4.0",
            citation=CITATION,
            links=[Link(kind="site", url="https://www.kaggle.com/competitions/name-that-llm")],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="cc979253567c04377b66e5b74f1a3a347c357823"
            ),
        )

    def columns(self) -> pl.Schema:
        return pl.Schema({"proxy": pl.Boolean})  # generated through the free Kaggle proxy

    def build(self, split: str) -> pl.DataFrame:
        pool = pl.read_parquet(io.BytesIO(self.download()), columns=COLUMNS)
        rows = self.parse(pool)
        log.info(f"ntl: {len(rows)} of {len(pool)} answer a prompt that every model answered")
        return rows

    @staticmethod
    def download() -> bytes:
        """The pool file of the pinned version; a public dataset needs no login."""
        url = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}"
        archive = zipfile.ZipFile(Download.path(f"{url}?datasetVersionNumber={VERSION}"))
        return archive.read(FILE)

    def parse(self, pool: pl.DataFrame) -> pl.DataFrame:
        """Unedited answers to the prompts every model answered; the model is the contributor's."""
        unedited = pool.filter(~pl.col("source_dataset").is_in(EDITED))
        answered_by = pl.col("model").n_unique().over("prompt_canon")
        return unedited.filter(answered_by == unedited["model"].n_unique()).select(
            sample_id=pl.format("ntl:{}", "id"),
            doc_id=pl.format("ntl:{}", "prompt_canon"),
            domain=pl.lit("ntl"),
            cls=pl.lit("generated"),
            model="model",
            condition="gen_reasoning",
            words_changed=pl.lit(1.0),
            text="text",
            proxy="flag_kb_proxy",
        )

    def tasks(self) -> list[Task]:
        return [Task(name="ntl", split="test", lead=Flagged(), metrics=[], leaderboard="ai")]
