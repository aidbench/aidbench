import polars as pl

from aidbench.metric import Metric


class Spearman(Metric, frozen=True):
    """Spearman's rho of a readout against a source column, over the rows that have both."""

    readout: str
    target: str

    def name(self) -> str:
        return f"spearman_{self.readout}"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        rho = pl.corr(self.readout, self.target, method="spearman").fill_nan(None)
        judged = rows.drop_nulls([self.readout, self.target])
        return judged.select(scope=pl.lit("all"), n=pl.len(), value=rho)
