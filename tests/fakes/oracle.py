"""Detectors that read the answer from a toy text; one class per variant."""

import polars as pl
import torch

from aidbench.detector import Desc, Detector

VERDICTS = {"human": "human", "edited": "mixed", "generated": "ai"}

COMMON = Desc(
    variant="right",
    version=1,
    repo=None,
    revision=None,
    license="Apache-2.0",
    batch_size=2,
    mixed=True,
)


class Oracle:
    def load(self, device: torch.device) -> None:
        pass

    def prepare(self, texts: list[str]) -> list[str]:
        return texts

    def predict(self, batch: list[str]) -> pl.DataFrame:
        return pl.DataFrame([self.readout(*t.split()) for t in batch])

    def readout(self, cls: str, share: str) -> dict[str, float | str]:
        return {"score": float(share), "verdict": VERDICTS[cls], "amount": float(share)}


class Right(Oracle, Detector[list[str]]):
    def desc(self) -> Desc:
        return COMMON


class CallsHuman(Oracle, Detector[list[str]]):
    def desc(self) -> Desc:
        return COMMON.model_copy(update={"variant": "human", "mixed": False})

    def readout(self, cls: str, share: str) -> dict[str, float | str]:
        return {"score": 0.0, "verdict": "human", "amount": 0.0}


class CallsAi(Oracle, Detector[list[str]]):
    def desc(self) -> Desc:
        update = {"variant": "ai", "mixed": False, "name": "Calls AI", "size": "1B"}
        return COMMON.model_copy(update=update)  # the one with a name and a size of its own

    def readout(self, cls: str, share: str) -> dict[str, float | str]:
        return {"score": 1.0, "verdict": "ai", "amount": 1.0}


class NoVerdict(Oracle, Detector[list[str]]):
    """Ranks as `Right` does and ships no verdict and no amount."""

    def desc(self) -> Desc:
        return COMMON.model_copy(update={"variant": "noverdict"})

    def readout(self, cls: str, share: str) -> dict[str, float | str]:
        return {"score": float(share)}
