"""A number a task reports, for all its rows or per class."""

from abc import ABC, abstractmethod

import polars as pl
from pydantic import BaseModel

from aidbench.detector import DetectorMeta

NONE = pl.DataFrame(schema={"scope": pl.String, "n": pl.Int64, "value": pl.Float64})


class Metric(BaseModel, ABC, frozen=True):
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        """`scope`, `n`, `value` from a task's rows with readouts: a row with scope `all`, or
        a row per `cls`."""

    def higher(self, scope: str) -> bool:
        """Whether a higher value is better in the scope: the board sorts and bolds by it."""
        return True

    def applies(self, detector: DetectorMeta) -> bool:
        """Whether the metric means anything for the detector; a report shows a dash if not."""
        return True
