"""Learner and native English essays from five public corpora, all human."""

import io
import json

import polars as pl

from aidbench.github import GitHub
from aidbench.link import Link
from aidbench.metrics.flagged import Flagged
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

LIANG = "Weixin-Liang/ChatGPT-Detector-Bias"
LIANG_REF = "1d05ed8242d4694a0ed7b73a79c52be8864470f9"
SOURCES = {  # corpus -> repo, commit, path
    "ellipse": (
        "scrosseye/ELLIPSE-Corpus",
        "710963bbf1acf23a28e40643d9f937d06f047dd4",
        "ELLIPSE_Final_github_train.csv",
    ),
    "pelic": (  # in Git LFS
        "ELI-Data-Mining-Group/PELIC-dataset",
        "c4526baeb8fb5d69732f9e2a8e1430b41ed38c53",
        "PELIC_compiled.csv",
    ),
    "toefl": (LIANG, LIANG_REF, "Data_and_Results/Human_Data/TOEFL_real_91/data.json"),
    "hewlett": (
        LIANG,
        LIANG_REF,
        "Data_and_Results/Human_Data/HewlettStudentEssay_real_88/data.json",
    ),
    "college": (LIANG, LIANG_REF, "Data_and_Results/Human_Data/CollegeEssay_real_70/data.json"),
}
PELIC_COLUMNS = ["answer_id", "L1", "level_id", "version", "text_len", "text"]
PELIC_MIN_WORDS = 50  # its `text_len` floor; half of its texts are one-paragraph answers
LEARNER_MIN_WORDS = 300  # Turnitin's protocol, which GPTZero follows
CITATION = """@article{crossley2023ellipse,
  title   = {The {English} {Language} {Learner} {Insight}, {Proficiency} and {Skills}
             {Evaluation} ({ELLIPSE}) {Corpus}},
  author  = {Crossley, Scott and Tian, Yu and Baffour, Perpetual and Franklin, Alex and
             Kim, Youngmeen and Morris, Wesley and Benner, Meg and Picou, Aigner and
             Boser, Ulrich},
  journal = {International Journal of Learner Corpus Research},
  volume  = {9},
  number  = {2},
  pages   = {248--269},
  year    = {2023},
  doi     = {10.1075/ijlcr.22026.cro}
}
@misc{juffs2020pelic,
  title     = {The University of Pittsburgh English Language Institute Corpus ({PELIC})},
  author    = {Juffs, Alan and Han, Na-Rae and Naismith, Ben},
  year      = {2020},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.3991977}
}
@article{liang2023gpt,
  title   = {{GPT} detectors are biased against non-native {English} writers},
  author  = {Liang, Weixin and Yuksekgonul, Mert and Mao, Yining and Wu, Eric and Zou, James},
  journal = {Patterns},
  volume  = {4},
  number  = {7},
  pages   = {100779},
  year    = {2023},
  doi     = {10.1016/j.patter.2023.100779}
}"""
OWN = pl.Schema(
    {
        "words": pl.Int32,  # split on whitespace
        "l1": pl.String,  # PELIC: the writer's first language
        "level": pl.Float64,  # PELIC: the writer's level
    }
)
LONG = pl.col("words") >= LEARNER_MIN_WORDS
TASKS = {  # task -> the rows it keeps
    "learner-ellipse": (pl.col("condition") == "ellipse") & LONG,
    "learner-pelic": (pl.col("condition") == "pelic") & LONG,
    "liang-toefl": pl.col("condition") == "toefl",  # the 91 essays 2023 detectors flagged
    "liang-native": pl.col("condition").is_in(["hewlett", "college"]),  # Liang's controls
}


class Esl(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="esl",
            title="ESL",  # ours: aidbench puts the set together
            description=(
                "Human essays by English learners and US students, for measuring false positives "
                "on learner writing"
            ),
            upstream=list(dict.fromkeys(f"https://github.com/{r}" for r, _, _ in SOURCES.values())),
            revision=None,  # one commit per repo, in SOURCES
            license=(
                "ELLIPSE CC BY 4.0, PELIC CC BY-NC-ND 4.0, Liang et al. an MIT badge in the "
                "README and no LICENSE file"
            ),
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://doi.org/10.1075/ijlcr.22026.cro",
                    title="ELLIPSE: Crossley et al., IJLCR 2023",
                ),
                Link(
                    kind="paper",
                    url="https://doi.org/10.5281/zenodo.3991977",
                    title="PELIC: Juffs et al., 2020",
                ),
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2304.02819",
                    title="Liang et al., Patterns 2023",
                ),
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        parts = []
        for corpus, (repo, ref, path) in SOURCES.items():
            github = GitHub(repo, ref)
            match corpus:
                case "ellipse":
                    raw = pl.read_csv(io.BytesIO(github.raw(path)), infer_schema_length=None)
                    parts.append(
                        self.rows(corpus, raw.select(id="text_id_kaggle", text="full_text"))
                    )
                case "pelic":
                    raw = pl.read_csv(
                        io.BytesIO(github.media(path)),
                        columns=PELIC_COLUMNS,
                        infer_schema_length=None,
                    )
                    parts.append(self.pelic(raw))
                case _:
                    docs = json.loads(github.raw(path))
                    texts = pl.DataFrame({"text": [d["document"] for d in docs]})
                    parts.append(self.rows(corpus, texts.with_row_index("id")))
        return pl.concat(parts, how="diagonal")

    def pelic(self, df: pl.DataFrame) -> pl.DataFrame:
        """First versions of at least 50 words, exact duplicates dropped."""
        keep = (
            (pl.col("version") == 1)
            & (pl.col("text_len") >= PELIC_MIN_WORDS)
            & pl.col("text").is_not_null()
        )
        df = df.filter(keep).unique(subset="text", keep="first", maintain_order=True)
        return self.rows("pelic", df.select(id="answer_id", text="text", l1="L1", level="level_id"))

    def rows(self, corpus: str, df: pl.DataFrame) -> pl.DataFrame:
        """`df` has `id` and `text`, and for PELIC `l1` and `level`."""
        row = pl.format(f"esl:{corpus}:{{}}", "id")
        return df.select(
            *[pl.col(c).cast(t) for c, t in OWN.items() if c in df.columns],
            sample_id=row,
            doc_id=row,
            domain=pl.lit("essay"),
            cls=pl.lit("human"),
            model=pl.lit(""),
            condition=pl.lit(corpus),
            text=pl.col("text").cast(pl.String),
            words=pl.col("text").str.count_matches(r"\S+").cast(pl.Int32),
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name=name,
                split="test",
                lead=Flagged(),
                metrics=[],
                leaderboard="human",
                where=where,
            )
            for name, where in TASKS.items()
        ]
