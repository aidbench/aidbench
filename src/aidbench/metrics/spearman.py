import polars as pl

from aidbench.metric import Metric


class Spearman(Metric, frozen=True):
    """Per group, Spearman's rho of a readout against a source column."""

    readout: str
    target: str

    def name(self) -> str:
        return f"spearman_{self.readout}"

    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        rho = pl.corr(self.readout, self.target, method="spearman").fill_nan(None)
        return rows.drop_nulls(self.readout).group_by("group").agg(n=pl.len(), value=rho)
