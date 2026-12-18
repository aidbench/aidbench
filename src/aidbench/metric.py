"""A number a task reports per group."""

from abc import ABC, abstractmethod

import polars as pl
from pydantic import BaseModel


class Metric(BaseModel, ABC, frozen=True):
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def describe(self) -> str:
        """One line for a report's legend: what the number is."""

    @abstractmethod
    def compute(self, rows: pl.DataFrame) -> pl.DataFrame:
        """`group`, `n`, `value` from a task's rows with readouts, `group` and `ai`."""
