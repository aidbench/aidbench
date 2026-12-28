"""WildOutlines: 2024-2026 web pages in eight formats, each labelled human or AI by Pangram."""

import logging
import re

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.link import Link
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

REPO = "rishanthrajendhran/WildOutlines"
REVISION = "2fb690de919dcaf6a12f53d52b6f3ccacb5cd10d"
COLUMNS = ["id", "text", "label", "format", "topic", "date", "word_count"]  # not the outlines
MIN_WORDS, MAX_WORDS = 100, 800  # of a page's opening
TERMINAL = (".", "!", "?", '"', "\u201d", "'", "\u2019", ")")  # a paragraph that ends a sentence
LINE = re.compile(r"[^\n]+")
CITATION = """@article{rajendhran2026idealens,
  title   = {{IdeaLens}: Detecting {AI} Ideas in Long-form Writing},
  author  = {Rajendhran, Rishanth and Choi, Minjoon and Russell, Jenna and Namuduri, Ramya and
             B{\\"o}l{\\"o}ni-Turgut, Deniz and Karpinska, Marzena and Wieting, John and
             Iyyer, Mohit},
  year    = {2026},
  journal = {arXiv preprint arXiv:2610.06778},
  url     = {https://arxiv.org/abs/2610.06778}
}"""
# of this set and of IdeaShift, both of the IdeaLens paper
LICENSE = "CC BY-NC-SA 4.0 at the pinned revision; MIT upstream since 2026-12-24"
LINKS = [
    Link(
        kind="paper",
        url="https://arxiv.org/abs/2610.06778",
        title="Rajendhran et al., 2026",
    ),
    Link(kind="code", url="https://github.com/RishanthRajendhran/IdeaLens"),
]
OWN = pl.Schema(
    {
        "topic": pl.String,
        "crawl": pl.Int32,  # the year
        "length": pl.String,  # `whole` when the opening is the page
    }
)
log = logging.getLogger(__name__)


class WildOutlines(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="wildoutlines",
            title="WildOutlines",
            description=(
                "Openings of 2024-2026 web pages in eight formats, labelled human or AI by the "
                "Pangram detector"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license=LICENSE,
            citation=CITATION,
            links=LINKS,
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="8117415eacf850fc6fd8147edf8e03357e4f1390"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        path = hf_hub_download(
            REPO, "data/test-00000-of-00001.parquet", repo_type="dataset", revision=REVISION
        )
        pages = pl.read_parquet(path, columns=COLUMNS)
        rows = self.parse(pages)
        log.info(f"wildoutlines/{split}: {len(pages) - len(rows)} of {len(pages)} have no opening")
        return rows

    def parse(self, pages: pl.DataFrame) -> pl.DataFrame:
        """A row per page that has an opening; the labels are a detector's, not ground truth."""
        page_id = pl.format(
            "wildoutlines:{}", pl.col("id").str.strip_prefix("<urn:uuid:").str.strip_suffix(">")
        )
        human = pl.col("label") == "human"
        return pages.select(
            sample_id=page_id,
            doc_id=page_id,
            domain="format",
            cls=pl.when(human).then(pl.lit("human")).otherwise(pl.lit("generated")),
            model=pl.when(human).then(pl.lit("")).otherwise(pl.lit("unknown")),
            condition="label",
            words_changed=pl.when(~human).then(1.0),
            text=pl.col("text").map_elements(WildOutlines.opening, return_dtype=pl.String),
            topic="topic",
            crawl=pl.col("date").str.slice(0, 4).cast(pl.Int32),
            length=pl.when(pl.col("word_count") <= MAX_WORDS)
            .then(pl.lit("whole"))
            .otherwise(pl.lit("opening")),
        ).filter(pl.col("text").is_not_null())

    @staticmethod
    def opening(page: str) -> str | None:
        """Whole paragraphs from the start, ending on a sentence, as the FineWeb hold-out cuts."""
        paras = [line.strip() for line in LINE.findall(page) if line.strip()]
        total, end = 0, 0
        for para in paras:
            words = len(para.split())
            if total + words > MAX_WORDS:
                break
            total, end = total + words, end + 1
        while end and not paras[end - 1].endswith(TERMINAL):  # a heading or a table row at the cut
            end -= 1
            total -= len(paras[end].split())
        return "\n\n".join(paras[:end]) if total >= MIN_WORDS else None

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="wildoutlines",
                split="test",
                lead=TprAtFpr(fpr=0.01),
                metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
                # off it: its humans are the pages Pangram calls human, and six of ten strong
                # detectors flag 6% of them, 26% of the 2026 crawl, so the 1% cut sits among them
                leaderboard=None,
            )
        ]
