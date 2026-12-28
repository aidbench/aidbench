"""AIAbstracts (Karr et al.): 2013-15 abstracts, their Gemini rewrites and regenerations."""

import json
import re

import polars as pl

from aidbench.github import GitHub
from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "JonathanKarr33/ai_humanization_and_detection_evaluation"
REF = "589525a55f03bcdb5facf886b94d2bbc765a7bb2"
COLLECTION = "2015_back_2013"  # not the 2023-25 abstracts or the Undetectable.AI outputs
MODEL = "gemini-3-flash"
VARIANTS = {  # directory -> class, condition
    "paper_jsons": ("human", "human"),
    "refine_abstract_only": ("edited", "rewritten"),
    "refine_abstract_article": ("edited", "rewritten"),  # with the article as context
    "new_article_only": ("generated", "regenerated"),  # from the article body
}
FILE = re.compile(
    rf"(papers|ai_improvement)/{COLLECTION}/([^/]+)/({'|'.join(VARIANTS)})/([^/]+)\.json"
)
CITATION = """@inproceedings{karr2026detection,
  title     = {Why {AI} Detection Fails for Academic Integrity},
  author    = {Karr, Jr., Jonathan A. and Khvatskii, Grigorii and Hua, Ting and
               Chawla, Nitesh V.},
  booktitle = {ACM AI Summit 2026 (AI Summit '26)},
  publisher = {ACM},
  year      = {2026},
  doi       = {10.1145/3806096.3844871},
  eprint    = {2608.11256},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2608.11256}
}"""


class AiAbstracts(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="aiabstracts",
            title="AIAbstracts",  # ours: the authors give the data no name
            description=(
                "Abstracts of 2013-15 papers from OpenAlex, with Gemini 3 Flash rewrites and "
                "regenerations from the article"
            ),
            upstream=[f"https://github.com/{REPO}"],
            revision=REF,
            license="none stated in the repo; the paper is CC BY 4.0",
            citation=CITATION,
            links=[
                Link(
                    kind="paper",
                    url="https://arxiv.org/abs/2608.11256",
                    title="Karr et al., ACM AI Summit 2026",
                )
            ],
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return pl.Schema({"variant": pl.String})  # the directory: which rewrite it is

    def build(self, split: str) -> pl.DataFrame:
        github = GitHub(REPO, REF)
        found = [(path, FILE.fullmatch(path)) for path in sorted(github.paths())]
        matched = [(path, match) for path, match in found if match]
        raws = github.raws([path for path, _ in matched])
        files = pl.DataFrame(
            {
                "field": [match[2] for _, match in matched],
                "variant": [match[3] for _, match in matched],
                "paper": [match[4] for _, match in matched],
                "abstract": [json.loads(raw)["abstract"] for raw in raws],
            }
        )
        return self.parse(files)

    def parse(self, files: pl.DataFrame) -> pl.DataFrame:
        """An abstract per file, with its field, variant directory and paper id."""
        originals = files.filter(variant="paper_jsons").select("paper", source="abstract")
        df = files.join(originals, on="paper", how="left", maintain_order="left").with_columns(
            cls=pl.col("variant").replace_strict({v: c for v, (c, _) in VARIANTS.items()}),
            source=pl.col("source").fill_null(""),
        )
        cls = pl.col("cls")
        return self.with_distance(df, "source", "abstract").select(
            sample_id=pl.format("aiabstracts:{}/{}", "paper", "variant"),
            doc_id=pl.format("aiabstracts:{}", "paper"),
            domain="field",
            cls=cls,
            model=pl.when(cls == "human").then(pl.lit("")).otherwise(pl.lit(MODEL)),
            condition=pl.col("variant").replace_strict({v: c for v, (_, c) in VARIANTS.items()}),
            words_changed=pl.when(cls == "generated").then(1.0).otherwise("changed"),
            text="abstract",
            variant="variant",
        )

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="aiabstracts",
                split="test",
                lead=TprAtFpr(fpr=0.05),  # 1% of 306 is three texts
                metrics=[Auroc(), Flagged(), MacroF1()],
                leaderboard="fpr5",
            )
        ]
