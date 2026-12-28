"""GEDE: student essays and LLM essays at falling levels of student contribution."""

import io
import sqlite3
import tempfile
import zipfile
from pathlib import Path

import polars as pl

from aidbench.github import GitHub
from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "lukasgehring/Assessing-LLM-Text-Detection-in-Educational-Contexts"
REF = "fc84dfe33619eefbc3a6014c191ad9a43f8543cc"
PATH = "database/database.db.zip"
ESSAYS = """
select a.id, a.question_id, a.is_human, a.answer, cast(a.rewrite_of as integer) as rewrite_of,
       j.model, j.prompt_mode, d.name as corpus
from answers a
join questions q on q.id = a.question_id
join datasets d on d.id = q.dataset_id
left join jobs j on j.id = a.job_id
order by a.id
"""
COHORT = {  # contribution level -> cohort of the Pangram 4 report's Table 21
    "human": "human",
    "improve-human": "improved_human",
    "rewrite-human": "rewrite_human",
    "task": "fully_generated",
    "summary": "fully_generated",
    "task+summary": "fully_generated",
    "task+resource": "fully_generated",
    "rewrite": "rewrite_llm",
    "dipper": "humanized",
}
CLASS = {"human": "human", "improve-human": "edited", "rewrite-human": "edited"}  # else generated
TABLE_21 = ["human", "fully_generated", "improved_human", "humanized"]
CITATION = """@misc{gehring2025gede,
  title  = {Limits of {LLM} Text Detectors in Education},
  author = {Gehring, Lukas and Paa{\\ss}en, Benjamin},
  year   = {2025},
  eprint = {2508.08096},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2508.08096}
}"""


class Gede(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="gede",
            title="GEDE",
            description=(
                "Student essays with GPT-4o-mini and Llama-3.3 essays at graded levels of "
                "student contribution"
            ),
            upstream=[f"https://github.com/{REPO}"],
            revision=REF,
            license="CC BY-NC-SA 4.0",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2508.08096",
                    title="Gehring & Paaßen, 2025",
                )
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return pl.Schema({"level": pl.String})  # the contribution level behind `condition`

    def build(self, split: str) -> pl.DataFrame:
        archive = zipfile.ZipFile(io.BytesIO(GitHub(REPO, REF).raw(PATH)))
        with tempfile.TemporaryDirectory() as tmp:  # in WAL mode: sqlite can't open it in memory
            db = Path(archive.extract(archive.namelist()[0], tmp))
            con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
            essays = pl.read_database(ESSAYS, con, infer_schema_length=None)
            con.close()
        return self.parse(essays)

    def parse(self, essays: pl.DataFrame) -> pl.DataFrame:
        """The blanked AAE human essays are dropped; an edit of one gets no distance."""
        level = (
            pl.when(pl.col("is_human") == 0)
            .then(pl.col("prompt_mode").str.replace(r"-\d+$", ""))  # rewrite-<job>, dipper-<job>
            .otherwise(pl.lit("human"))
        )
        sources = essays.select(rewrite_of="id", source="answer")
        df = (
            essays.filter(pl.col("answer").fill_null("").str.strip_chars() != "")
            .join(sources, on="rewrite_of", how="left", maintain_order="left")
            .with_columns(level=level, source=pl.col("source").fill_null(""))
            .with_columns(cls=pl.col("level").replace_strict(CLASS, default="generated"))
        )
        cls = pl.col("cls")
        return self.with_distance(df, "source", "answer").select(
            sample_id=pl.format("gede:{}", "id"),
            doc_id=pl.format("gede:{}", "question_id"),
            domain="corpus",
            cls=cls,
            model=pl.when(cls == "human").then(pl.lit("")).otherwise("model"),
            condition=pl.col("level").replace_strict(COHORT),
            words_changed=pl.when(cls == "generated").then(1.0).otherwise("changed"),
            text="answer",
            level="level",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="gede",
                split="test",
                lead=TprAtFpr(fpr=0.01),
                metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
                leaderboard="fpr1",
                where=pl.col("condition").is_in(TABLE_21),  # an improved essay counts as AI
            )
        ]
