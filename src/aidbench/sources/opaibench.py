"""OpAI-Bench: human documents and eight cumulative AI edits each, with their AI share."""

import polars as pl
from huggingface_hub import HfApi, hf_hub_download

from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.gap import Gap
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.spearman import Spearman
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "OpAI-Bench1/OpAI-Bench"
REVISION = "072c03c7051409346aaba05168d183cf6d863ee9"
FILES = "default/test/"  # a csv per domain and generator
COLUMNS = pl.Schema(  # the span, token and sentence labels stay in the csv
    {
        "record_id": pl.String,
        "document_hash_id": pl.String,
        "domain": pl.String,
        "generator": pl.String,
        "edit_operation": pl.String,
        "version": pl.String,
        "text": pl.String,
        "ai_char_ratio": pl.Float64,
    }
)
CITATION = """@misc{bsharat2026opaibench,
  title  = {Operation-Guided Progressive Human-to-{AI} Text Transformation Benchmark for
            Multi-Granularity {AI}-Text Detection},
  author = {Bsharat, Sondos Mahmoud and Liu, Jiacheng and Zhao, Xiaohan and Yao, Tianjun and
            Shang, Xinyi and Tang, Yi and Cui, Jiacheng and Elhagry, Ahmed and
            Al Khatib, Salwa K. and Li, Hao and Khan, Salman and Shen, Zhiqiang},
  year   = {2026},
  eprint = {2606.06481},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2606.06481}
}"""
OWN = pl.Schema(
    {
        "version": pl.String,  # v0 the human document, v1..v8 after each edit
        "edit_operation": pl.String,
        "ai_char_ratio": pl.Float64,  # 0 on v0
        "generator": pl.String,  # also on v0: its trajectory's
    }
)


class OpAiBench(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="opaibench",
            title="OpAI-Bench",
            description=(
                "Human essays, news, reports and abstracts, each rewritten sentence by sentence "
                "by an LLM over eight versions"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="Apache-2.0",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2606.06481",
                    title="Bsharat et al., 2026",
                ),
                Link(kind="code", url="https://github.com/VILA-Lab/OpAI-Bench"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        names = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)
        frames = [
            pl.read_csv(
                hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION),
                columns=COLUMNS.names(),
                schema_overrides=COLUMNS,
            )
            for name in sorted(names)
            if name.startswith(FILES)
        ]
        return self.parse(pl.concat(frames))

    def parse(self, df: pl.DataFrame) -> pl.DataFrame:
        """A trajectory per document and generator; a document's v0 repeats per generator."""
        human = pl.col("version") == "v0"
        return df.select(
            sample_id=pl.format("opaibench:{}", "record_id"),
            doc_id=pl.format("opaibench:{}", "document_hash_id"),
            domain="domain",
            cls=pl.when(human).then(pl.lit("human")).otherwise(pl.lit("edited")),
            model=pl.when(human).then(pl.lit("")).otherwise("generator"),
            condition="version",
            words_changed=pl.when(~human).then("ai_char_ratio"),
            text="text",
            **{c: c for c in OWN.names()},
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="opaibench",
                split="test",
                lead=TprAtFpr(fpr=0.01),
                metrics=[
                    TprAtFpr(fpr=0.05),
                    Auroc(),
                    Flagged(),
                    MacroF1(),
                    Spearman(readout="amount", target="ai_char_ratio"),
                    Gap(target="ai_char_ratio", by="version"),  # Pangram 4's Table 29
                ],
                leaderboard="fpr1",
            )
        ]
