"""DetectRL: four domains against four LLMs, under prompt, paraphrase, perturbation and mixing."""

import json
import re

import numpy as np
import polars as pl
from datasets import Dataset

from aidbench.github import GitHub
from aidbench.metric import NONE, Metric
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "NLP2CT/DetectRL"
REF = "3472f0ae3cc81133c821e901f6d5c8f79c60dd23"
TEST_FILE = re.compile(r"Benchmark/Benchmark_Data/([^/]+/[^/]+_test)\.json")
ATTACKS = {  # the five files of the multi-attack task
    "Direct_Prompt/direct_prompt_test": "attack:direct",
    "Prompt_Attacks/prompt_attacks_llm_test": "attack:prompt",
    "Paraphrase_Attacks/paraphrase_attacks_llm_test": "attack:paraphrase",
    "Perturbation_Attacks/perturbation_attacks_llm_test": "attack:perturbation",
    "Data_Mixing/data_mixing_attacks_test": "attack:mixing",
}
LLM_PROMPTS = ["direct_prompt", "prompt_few_shot", "prompt_SICO"]
HUMAN_SOURCES = ["abstract", "document", "story", "content"]
CITATION = """@inproceedings{wu2024detectrl,
  title     = {{DetectRL}: Benchmarking {LLM}-Generated Text Detection in Real-World Scenarios},
  author    = {Wu, Junchao and others},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and
               Benchmarks Track},
  year      = {2024}
}"""
OWN = pl.Schema(
    {
        "data_type": pl.String,
        "settings": pl.List(pl.String),  # the sub-settings whose test files hold the text
    }
)


class DetectRlF1(Metric, frozen=True):
    """The leaderboard's F1 of a task: per sub-setting at its best Youden cut, then the mean."""

    prefix: str  # domain, llm or attack

    def name(self) -> str:
        return f"f1_{self.prefix}"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        members = rows.explode("settings").filter(
            pl.col("settings").str.starts_with(f"{self.prefix}:")
        )
        f1 = [
            DetectRlF1.f1(part["score"].to_numpy(), (part["cls"] == "generated").to_numpy())
            for part in members.drop_nulls("score").partition_by("settings")
        ]  # the set's own labels: a paraphrased human text is human
        if not f1:
            return NONE
        n = members["sample_id"].n_unique()
        return pl.DataFrame({"scope": ["all"], "n": [n], "value": [float(np.mean(f1))]})

    @staticmethod
    def f1(score: np.ndarray, ai: np.ndarray) -> float:
        """F1 of the AI class at the highest cut with the largest Youden's J; ties at it are AI."""
        order = np.argsort(-score, kind="stable")
        score, ai = score[order], ai[order]
        last = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]  # the end of each tie
        caught, flagged = np.cumsum(ai)[last], np.cumsum(~ai)[last]
        best = np.argmax(caught / max(ai.sum(), 1) - flagged / max((~ai).sum(), 1))
        return float(2 * caught[best] / (caught[best] + flagged[best] + ai.sum()))


class DetectRl(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="detectrl",
            description="48,586 distinct test texts of DetectRL's 51 test files, by sub-setting",
            upstream=f"github.com/{REPO}",
            revision=REF,
            license="none stated; the authors ask for academic use",
            citation=CITATION,
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> Dataset:
        github = GitHub(REPO, REF)
        paths = [path for path in sorted(github.paths()) if TEST_FILE.fullmatch(path)]
        files = [
            pl.DataFrame(json.loads(raw), infer_schema_length=None).with_columns(
                file=pl.lit(path.removeprefix("Benchmark/Benchmark_Data/").removesuffix(".json"))
            )
            for path, raw in zip(paths, github.raws(paths), strict=True)
        ]
        return Dataset.from_polars(self.parse(pl.concat(files, how="diagonal")))

    @staticmethod
    def setting(file: str) -> str | None:
        """The sub-setting a test file is, of the three tasks with a file per sub-setting."""
        if file in ATTACKS:
            return ATTACKS[file]
        task = re.fullmatch(r"Multi_(?:Domain|LLM)/multi_(domain|llm)s_(.+)_test", file)
        return f"{task[1]}:{task[2]}" if task else None

    def parse(self, rows: pl.DataFrame) -> pl.DataFrame:
        """A row per distinct text; AI by its `data_type`, as GPTZero labels it."""
        setting = pl.col("file").map_elements(DetectRl.setting, return_dtype=pl.String)
        texts = (
            rows.with_columns(setting=setting)
            .group_by("text", maintain_order=True)
            .agg(
                pl.col("data_type").first(),
                pl.col("llm_type").drop_nulls().first(),  # the Varying_Length files have none
                settings=pl.col("setting").drop_nulls().unique(maintain_order=True),
            )
            .with_row_index("row")
        )
        kind = pl.col("data_type")
        ai = kind.str.ends_with("_llm") | kind.is_in(LLM_PROMPTS)
        condition = (
            pl.when(kind.is_in(HUMAN_SOURCES))
            .then(pl.lit("human"))
            .when(kind == "direct_prompt")
            .then(pl.lit("ai_direct"))
            .when(kind.str.starts_with("prompt_"))
            .then(pl.lit("ai_prompt"))
            .when(kind.str.starts_with("paraphrase_"))
            .then(pl.when(ai).then(pl.lit("ai_paraphrased")).otherwise(pl.lit("human_paraphrased")))
            .otherwise(
                pl.when(ai).then(pl.lit("ai_perturbed")).otherwise(pl.lit("human_perturbed"))
            )
        )
        cls = (  # an LLM's paraphrase of a human text counts as edited, as on the other sets
            pl.when(ai)
            .then(pl.lit("generated"))
            .when(condition == "human_paraphrased")
            .then(pl.lit("edited"))
            .otherwise(pl.lit("human"))
        )
        row = pl.format("detectrl:{}", "row")
        return texts.select(
            sample_id=row,
            doc_id=row,
            domain="data_type",
            cls=cls,
            model=pl.when(ai).then(pl.col("llm_type").fill_null("")).otherwise(pl.lit("")),
            condition=condition,
            words_changed=pl.when(ai).then(1.0),
            text="text",
            data_type="data_type",
            settings="settings",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="detectrl",
                split="test",
                lead=Auroc(),
                metrics=[
                    TprAtFpr(fpr=0.01),
                    Flagged(),
                    MacroF1(),
                    *[DetectRlF1(prefix=prefix) for prefix in ["domain", "llm", "attack"]],
                ],
            )
        ]
