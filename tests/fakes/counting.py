"""`Right`, counting its `load` calls and the texts it scores."""

import polars as pl
import torch

from aidbench.detector import DetectorMeta
from fakes.oracle import COMMON, Right


class Counting(Right):
    def __init__(self, version: int = 1, batch_size: int = 2) -> None:
        self.version = version
        self.batch_size = batch_size
        self.loads = 0
        self.scored = 0

    def meta(self) -> DetectorMeta:
        update = {"variant": "counting", "version": self.version, "batch_size": self.batch_size}
        return COMMON.model_copy(update=update)

    def load(self, device: torch.device) -> None:
        self.loads += 1

    def predict(self, batch: list[str]) -> pl.DataFrame:
        self.scored += len(batch)
        return super().predict(batch)
