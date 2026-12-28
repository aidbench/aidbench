"""APT-Eval: 300 human texts polished by five LLMs to set degrees and percentages."""

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.spearman import Spearman
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "smksaha/apt-eval"
REVISION = "1a183126ec24791c14c3a3254e8cdb5c58935d27"
CITATION = """@inproceedings{saha-feizi-2025-almost,
  title     = {Almost {AI}, Almost Human: The Challenge of Detecting {AI}-Polished Writing},
  author    = {Saha, Shoumik and Feizi, Soheil},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2025},
  year      = {2025},
  address   = {Vienna, Austria},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.findings-acl.1303/},
  pages     = {25414--25431}
}"""
OWN = pl.Schema(
    {
        "polish_type": pl.String,
        "polishing_degree": pl.String,
        "polishing_percent": pl.Float64,
        "sem_similarity": pl.Float64,  # of the original, by bert-base-uncased [CLS] cosine
        "levenshtein_distance": pl.Float64,  # from the original, normalized, over words
        "jaccard_distance": pl.Float64,
    }
)
ITSELF = {"sem_similarity": 1.0, "levenshtein_distance": 0.0, "jaccard_distance": 0.0}


class AptEval(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="apteval",
            title="APT-Eval",
            description=(
                "300 pre-LLM human texts and 14,650 versions of them polished by five LLMs at "
                "set levels"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license="MIT (HF card); the human texts come from MixSet's sources",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://aclanthology.org/2025.findings-acl.1303/",
                    title="Saha & Feizi, ACL 2025 Findings",
                ),
                Link(kind="code", url="https://github.com/ShoumikSaha/ai-polished-text"),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="798c99ca81b7de709f0784f1c13d8148b64526a0"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        human, polished = (
            pl.read_csv(
                hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION),
                infer_schema_length=None,
            )
            for name in ("original.csv", "merged_apt_eval_dataset.csv")
        )
        return self.parse(human, polished)

    def parse(self, human: pl.DataFrame, polished: pl.DataFrame) -> pl.DataFrame:
        """Humans first, at the distances of a text to itself, then the polished rows.
        Upstream links no polished row to its original, so `doc_id` stays null."""
        human = human.with_columns(
            cls=pl.lit("human"),
            polisher=pl.lit(""),
            **{c: pl.lit(v) for c, v in ITSELF.items()},
        )
        polished = polished.with_columns(cls=pl.lit("edited"))
        rows = pl.concat(
            [df.cast({c: t for c, t in OWN.items()}) for df in (human, polished)],
            how="diagonal",
        )
        edited = pl.col("cls") == "edited"
        percent = pl.format(
            "{}%", pl.col("polishing_percent").cast(pl.Int32).cast(pl.String).str.zfill(2)
        )
        return rows.select(
            sample_id=pl.format(
                "apteval:{}:{}",
                pl.when(edited).then(pl.lit("polished")).otherwise(pl.lit("human")),
                "id",
            ),
            domain="domain",
            cls="cls",
            model="polisher",
            condition=pl.when(~edited)
            .then(pl.lit("human"))
            .otherwise(pl.coalesce("polishing_degree", percent)),
            words_changed=pl.when(edited).then("levenshtein_distance"),
            text="generation",
            **{c: c for c in OWN.names()},
        )

    def tasks(self) -> list[Task]:
        distance = "levenshtein_distance"
        return [
            Task(
                name="apteval",
                split="test",
                lead=TprAtFpr(fpr=0.05),  # 1% of the 300 humans would be three texts
                metrics=[
                    Auroc(),
                    Flagged(),
                    MacroF1(),
                    Spearman(readout="score", target=distance),
                    Spearman(readout="amount", target=distance),
                ],
                leaderboard="fpr5",
            )
        ]
