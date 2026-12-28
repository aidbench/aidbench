"""IdeaShift: WildOutlines pages and GPT-5.6 documents written from more and more of each page."""

import logging

import polars as pl
from huggingface_hub import hf_hub_download

from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.spearman import Spearman
from aidbench.metrics.tpr_at_fpr import TprAtFpr
from aidbench.schema import Schema
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.sources.wildoutlines import CITATION, LICENSE, LINKS, WildOutlines
from aidbench.task import Task

REPO = "rishanthrajendhran/IdeaShift"
REVISION = "0d7def736d9c13b026f3a197d0f2b4c043fc5ebd"
# level 0 has the page's type only, then a focus, its themes, themes and section order, the full
# outline, and the outline with an instruction to add nothing
SPLITS = ["source", "level_0", "level_1", "level_2", "level_3", "level_4", "level_5"]
COLUMNS = ["seed_id", "seed_author", "generator", "format", "text"]
STORED = {  # a detector whose P(AI) the set stores -> the paper's cut, and whether it is `>=`
    "pangram4": (0.5, True),  # its AI share plus half its assisted share
    "proselens": (0.395, False),  # 1% of the WildOutlines calibration split
    "idealens": (0.863, False),
}
OWN = pl.Schema(
    {
        "seed_author": pl.String,  # Pangram's label of the page
        "level": pl.Int32,  # null on the source pages
        **{f"{d}_pred": Schema.VERDICT for d in STORED},
        **{f"{d}_score": pl.Float64 for d in STORED},
    }
)
log = logging.getLogger(__name__)


class IdeaShift(Source):
    def meta(self) -> SourceMeta:
        return SourceMeta(
            name="ideashift",
            title="IdeaShift",
            description=(
                "500 web pages and six GPT-5.6 documents for each, written from prompts that give "
                "more of the page's plan"
            ),
            upstream=[f"https://huggingface.co/datasets/{REPO}"],
            revision=REVISION,
            license=LICENSE,
            citation=CITATION,
            links=LINKS,
            splits=["test"],
            snapshot=Snapshot(
                repo="aidbench/data", revision="588cb237c0598d7d412417d7e15004750fa0b5f3"
            ),
        )

    def columns(self) -> pl.Schema:
        return OWN

    def build(self, split: str) -> pl.DataFrame:
        columns = COLUMNS + [f"{d}_p_ai" for d in STORED]
        pages = pl.concat(
            pl.read_parquet(
                hf_hub_download(
                    REPO, f"data/{name}.parquet", repo_type="dataset", revision=REVISION
                ),
                columns=columns,
            ).with_columns(split=pl.lit(name))
            for name in SPLITS
        )
        rows = self.parse(pages)
        log.info(f"ideashift/{split}: {len(pages) - len(rows)} of {len(pages)} have no opening")
        return rows

    def parse(self, pages: pl.DataFrame) -> pl.DataFrame:
        """A row per document with an opening, cut as WildOutlines cuts its pages."""
        seed = pl.col("seed_id").str.strip_prefix("<urn:uuid:").str.strip_suffix(">")
        source = pl.col("split") == "source"
        human = source & (pl.col("seed_author") == "human")
        return pages.select(
            sample_id=pl.when(source)
            .then(pl.format("ideashift:{}", seed))
            .otherwise(pl.format("ideashift:{}/{}", seed, "split")),
            doc_id=pl.format("ideashift:{}", seed),
            domain="format",
            cls=pl.when(human).then(pl.lit("human")).otherwise(pl.lit("generated")),
            model=pl.when(human)
            .then(pl.lit(""))
            .otherwise(pl.col("generator").fill_null("unknown")),
            condition="split",
            words_changed=pl.when(~human).then(1.0),
            text=pl.col("text").map_elements(WildOutlines.opening, return_dtype=pl.String),
            seed_author="seed_author",
            level=pl.col("split").str.strip_prefix("level_").cast(pl.Int32, strict=False),
            **{
                f"{d}_pred": IdeaShift.verdict(d, cut, inclusive)
                for d, (cut, inclusive) in STORED.items()
            },
            **{f"{d}_score": f"{d}_p_ai" for d in STORED},
        ).filter(pl.col("text").is_not_null())

    @staticmethod
    def verdict(detector: str, cut: float, inclusive: bool) -> pl.Expr:
        """`ai` or `human` at the paper's cut; null where the detector gave no score."""
        p_ai = pl.col(f"{detector}_p_ai")
        ai = p_ai >= cut if inclusive else p_ai > cut
        return pl.when(ai).then(pl.lit("ai")).when(~ai).then(pl.lit("human"))

    def tasks(self) -> list[Task]:
        return [
            Task(
                name="ideashift",
                split="test",
                lead=TprAtFpr(fpr=0.05),  # 1% of the 234 humans would be two texts
                metrics=[
                    Auroc(),
                    Flagged(),
                    MacroF1(),
                    Spearman(readout="score", target="level"),  # over the generated levels
                ],
                leaderboard="fpr5",
            )
        ]
