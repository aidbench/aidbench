import polars as pl

from aidbench.detector import DetectorMeta
from aidbench.metric import NONE, Metric

REFERENCE = {"human": "human", "edited": "mixed", "generated": "ai"}  # `cls` as a verdict


class MacroF1(Metric, frozen=True):
    """The mean F1 over the classes of the detector's own three-way verdict against `cls`;
    a class counts when it is in the reference or the verdicts."""

    def name(self) -> str:
        return "f1"

    def applies(self, detector: DetectorMeta) -> bool:
        """Only to three-way detectors: a binary one never says mixed."""
        return detector.mixed

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        judged = rows.drop_nulls("verdict").select(
            ref=pl.col("cls").cast(pl.String).replace_strict(REFERENCE),
            pred=pl.col("verdict").cast(pl.String),
        )
        if judged.is_empty():
            return NONE
        f1s = []
        for c in set(judged["ref"]) | set(judged["pred"]):
            ref, pred = judged["ref"] == c, judged["pred"] == c
            f1s.append(2 * (ref & pred).sum() / (ref.sum() + pred.sum()))
        return pl.DataFrame({"scope": ["all"], "n": [len(judged)], "value": [sum(f1s) / len(f1s)]})
