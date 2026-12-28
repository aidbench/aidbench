"""PERSUADE 2.0: argumentative essays by US students of grades 6 to 12, all human."""

import hashlib
import io
import zipfile

import polars as pl

from aidbench.download import Download
from aidbench.errors import AidbError
from aidbench.link import Link
from aidbench.metrics.flagged import Flagged
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
FILES = {  # the corpus's split -> its Google Drive file, linked from the corpus README
    "train": (
        "13phHyDzIsb0MHyJr6q-B-qIa9P2tM135",
        "f61319edd8bf16a982711ea0399fad59c05afaec05cdf0767f16a2c05c467e23",
    ),
    "test": (
        "1K1SIJiG-2zWgMlTzxQeYOcLwOsFaVel1",
        "51c907f90b1303d610e8fcd8c0cbf3656ec88116bc34b60b93794affa77facb2",
    ),
}
TEST_PASSWORD = b"persuade_test"  # printed in the README
COLUMNS = ["essay_id_comp", "competition_set", "full_text", "prompt_name"]
CITATION = """@article{crossley2024persuade,
  title   = {A large-scale corpus for assessing written argumentation: {PERSUADE} 2.0},
  author  = {Crossley, Scott A. and Tian, Yu and Baffour, Perpetual and Franklin, Alex and
             Benner, Meg and Boser, Ulrich},
  journal = {Assessing Writing},
  year    = {2024}
}"""


class Persuade(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="persuade",
            title="PERSUADE 2.0",
            description=(
                "25,996 human-written argumentative essays by US students in grades 6 to 12, for "
                "false positives"
            ),
            # the repo's README links the files, which are on Google Drive
            upstream=["https://github.com/scrosseye/persuade_corpus_2.0"],
            revision=None,  # Drive has no revisions: each file is pinned by its sha256
            license="CC BY 4.0",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://doi.org/10.1016/j.asw.2024.100865",
                    title="Crossley et al., Assessing Writing 2024",
                )
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="cc979253567c04377b66e5b74f1a3a347c357823"
            ),
        )

    def columns(self) -> pl.Schema:
        return pl.Schema({"prompt": pl.String})

    def build(self, split: str) -> pl.DataFrame:
        train = self.download(*FILES["train"])
        archive = zipfile.ZipFile(io.BytesIO(self.download(*FILES["test"])))
        test = archive.read(archive.namelist()[0], pwd=TEST_PASSWORD)
        rows = pl.concat(
            pl.read_csv(io.BytesIO(raw), columns=COLUMNS, infer_schema_length=0)
            for raw in (train, test)
        )
        return self.parse(rows)

    @staticmethod
    def download(file_id: str, sha256: str) -> bytes:
        path = Download.path(DRIVE.format(file_id))
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            path.unlink()  # not kept: the next build downloads it again
            raise AidbError(f"persuade: Google Drive file {file_id} is not the pinned one")
        return data

    def parse(self, rows: pl.DataFrame) -> pl.DataFrame:
        """The files have a row per discourse element, each with the whole essay."""
        essays = rows.unique(subset="essay_id_comp", keep="first", maintain_order=True)
        essay = pl.format("persuade:{}", "essay_id_comp")
        return essays.select(
            sample_id=essay,
            doc_id=essay,
            domain=pl.lit("essay"),
            cls=pl.lit("human"),
            model=pl.lit(""),
            condition="competition_set",  # the corpus's split, train or test
            text="full_text",
            prompt="prompt_name",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(  # as Pangram counts
                name="persuade", split="test", lead=Flagged(), metrics=[], leaderboard="human"
            ),
            Task(
                name="persuade-test",
                split="test",
                lead=Flagged(),
                metrics=[],
                leaderboard="human",
                where=pl.col("condition") == "test",  # the 10,402 GPTZero reports
            ),
        ]
