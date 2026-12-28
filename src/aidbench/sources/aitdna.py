"""AITDNA: documents written in an editor that logged who wrote each token, most with an LLM."""

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.gap import Gap
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.spearman import Spearman
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "UKPLab/AITDNA"
REVISION = "21d77f7d44833507750c0da309295c4147c1bda5"
AI_AUTHORS = ["Bot", "Mixed"]  # tokens the assistant wrote or co-wrote
CITATION = """@article{dycke2026youraitextmine,
  title   = {'Your AI Text is not Mine': Redefining and Evaluating AI-generated Text Detection
             under Realistic Assumptions},
  author  = {Nils Dycke and Marina Sakharova and Nico Daheim and Iryna Gurevych},
  year    = {2026},
  journal = {arXiv preprint arXiv:2606.04906},
  url     = {https://arxiv.org/abs/2606.04906}
}"""
OWN = pl.Schema(
    {
        "ai_share": pl.Float64,  # of the document's tokens, by the assistant
        "task": pl.String,
    }
)


class Aitdna(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="aitdna",
            title="AITDNA",
            description=(
                "362 English texts from user studies, 267 co-written with one of five LLMs, with "
                "each token's author logged"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="CC BY-SA 4.0 and GPL 2.0 (HF card)",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2606.04906",
                    title="Dycke et al., 2026",
                ),
                Link(kind="code", url="https://github.com/UKPLab/arxiv2026-aitdna"),
                Link(kind="site", url="https://ukplab.github.io/arxiv2026-aitdna/"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        documents, tokens = (
            pl.read_parquet(
                hf_hub_download(
                    REPO,
                    f"{config}/test-00000-of-00001.parquet",
                    repo_type="dataset",
                    revision=REVISION,
                )
            )
            for config in ("document", "token")
        )
        return self.parse(documents, tokens)

    def parse(self, documents: pl.DataFrame, tokens: pl.DataFrame) -> pl.DataFrame:
        """The two configs hold the same documents in order: whole, and as tokens with authors."""
        author = pl.col("data").list.eval(pl.element().struct.field("author"))
        ai_share = tokens.select(author.list.eval(pl.element().is_in(AI_AUTHORS)).list.mean())
        df = documents.with_columns(ai_share=ai_share["data"]).with_row_index("row")
        meta = pl.col("metadata").struct
        human = meta.field("human_only")
        return df.select(
            sample_id=pl.format("aitdna:{}", "row"),
            doc_id=pl.format("aitdna:{}", "row"),
            domain=meta.field("setting"),
            cls=pl.when(human).then(pl.lit("human")).otherwise(pl.lit("edited")),
            model=pl.when(human).then(pl.lit("")).otherwise(meta.field("model").fill_null("")),
            condition=pl.when(human).then(pl.lit("human")).otherwise(pl.lit("cowritten")),
            words_changed=pl.when(~human).then("ai_share"),
            text=pl.col("data").list.first().struct.field("text"),
            ai_share="ai_share",
            task=meta.field("task"),
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="aitdna",
                split="test",
                lead=TprAtFpr(fpr=0.05),  # 1% of the 95 humans would be one text
                metrics=[
                    Auroc(),
                    Flagged(),
                    MacroF1(),
                    Spearman(readout="amount", target="ai_share"),
                    Gap(target="ai_share", by=None),
                ],
                leaderboard="fpr5",
            )
        ]
