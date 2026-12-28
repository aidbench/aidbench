"""ARB: human texts, four open models' texts on their topics, and LLM rewrites of both."""

import logging

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "giper45/ARB-Dataset"
REVISION = "e03387f3d53efcaec9ca068c8e902e5f55611fe9"
GENERATORS = {  # the file's alias -> HF id, as the paper's Table 4 names them
    "llama32_3b": "meta-llama/Llama-3.2-3B-Instruct",
    "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
    "mistral7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "gemma2_9b": "google/gemma-2-9b-it",
}
# free_llm: the model writes on the text's topic; h2l: it rewrites the human text; llm2l: it
# rewrites its own free_llm text. A rewrite of a human text is an edit, of a generation not.
REGIMES = {"human": "human", "free_llm": "generated", "h2l": "edited", "llm2l": "generated"}
MIN_WORDS = 50  # under it: refusals and broken generations, 0.6% of the generated rows
CITATION = """@misc{perrone2026arb,
  title  = {{ARB}: A Matched Authorship-Rewriting Benchmark Dataset for {AI}-Text Detector
            Evaluation},
  author = {Perrone, Gaetano and Romano, Simon Pietro},
  year   = {2026},
  eprint = {2607.29539},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2607.29539}
}"""
log = logging.getLogger(__name__)


class Arb(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="arb",
            title="ARB",
            description=(
                "Human texts matched with four open models' generations on their topics and "
                "rewrites of both"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="Apache-2.0",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2607.29539",
                    title="Perrone & Romano, 2026",
                ),
                Link(kind="code", url="https://github.com/giper45/arb-dataset"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="588cb237c0598d7d412417d7e15004750fa0b5f3"
            ),
        )

    def build(self, split: str) -> pl.DataFrame:
        path = hf_hub_download(REPO, "data/arb.parquet", repo_type="dataset", revision=REVISION)
        texts = pl.read_parquet(path)
        rows = self.parse(texts)
        log.info(f"arb/{split}: {len(texts) - len(rows)} of {len(texts)} under {MIN_WORDS} words")
        return rows

    def parse(self, texts: pl.DataFrame) -> pl.DataFrame:
        """A row per text; `source_text` is a rewrite's input, the human text on `h2l`."""
        kept = texts.filter(pl.col("text").str.count_matches(r"\S+") >= MIN_WORDS).with_columns(
            cls=pl.col("regime").replace_strict(REGIMES),
            source_text=pl.col("source_text").fill_null(""),
        )
        cls = pl.col("cls")
        return self.with_distance(kept, "source_text", "text").select(
            sample_id=pl.format("arb:{}", "id"),
            doc_id=pl.format("arb:{}", "pair_id"),
            domain="source_dataset",
            cls=cls,
            model=pl.col("generator_model").replace_strict(GENERATORS, default=""),
            condition="regime",
            words_changed=pl.when(cls == "generated").then(1.0).otherwise("changed"),
            text="text",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="arb",
                split="test",
                lead=TprAtFpr(fpr=0.01),
                metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
                leaderboard="fpr1",
            )
        ]
