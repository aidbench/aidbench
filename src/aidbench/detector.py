"""A detector: its settings in a pydantic meta, and its readouts for a batch of rows."""

from abc import ABC, abstractmethod

import polars as pl
import torch
from pydantic import BaseModel

import aidbench.detectors
from aidbench.errors import AidbError
from aidbench.scan import Scan
from aidbench.schema import Schema

PACKAGE = "aidbench.detectors"
INPUTS = pl.Schema(  # what a detector sees of a row, never its labels
    {
        "source": pl.String,
        "split": pl.String,
        "sample_id": pl.String,  # with `source` and `split`, joins to the source's own columns
        "text": pl.String,
    }
)
READOUTS = pl.Schema(
    {
        "score": pl.Float32,  # ranks texts, higher is more AI
        "verdict": Schema.VERDICT,  # its own verdict; a binary one says human or ai
        "amount": pl.Float32,  # its predicted share of AI text; null when it has none
    }
)


class DetectorMeta(BaseModel, frozen=True):
    variant: str  # the flavour: a model size, a compression engine
    version: int  # of the implementation: bump it when a change alters the readouts
    repo: str | None = None  # the weights on HF
    revision: str | None = None  # the weights revision
    reference: str = ""  # a paper or a model card
    license: str = ""  # of the weights
    batch_size: int
    mixed: bool = False  # whether its verdict can say mixed; a binary one says only human or ai


class Detector(ABC):
    @abstractmethod
    def meta(self) -> DetectorMeta: ...

    @abstractmethod
    def load(self, device: torch.device) -> None:
        """Loads the model on this process's device; under `accelerate launch` every GPU holds a
        copy. Imports of the detector's own libraries go here, so listing detectors stays cheap."""

    @abstractmethod
    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        """`READOUTS` per row of `INPUTS`, in order, and its own `columns`; `verdict` and
        `amount` may be left out."""

    def columns(self) -> pl.Schema:
        """Its own readout columns: `predict` gives them too, and the results keep them."""
        return pl.Schema()

    def name(self) -> str:
        """Its module: `mesmer` for `aidbench.detectors.mesmer`, the full path for any other."""
        return type(self).__module__.removeprefix(f"{PACKAGE}.")

    @staticmethod
    def bundled() -> list[str]:
        return Scan.names(aidbench.detectors)

    @staticmethod
    def find(name: str, variant: str | None) -> list[Detector]:
        """The detectors of a module, `aidbench.detectors.<name>` for a bare name; one variant
        if given."""
        path = name if "." in name else f"{PACKAGE}.{name}"
        found = Scan.instances(path, Detector)
        if found is None:
            bundled = ", ".join(Detector.bundled())
            raise AidbError(f"no detector {name!r}; bundled: {bundled}, or a dotted path")
        variants = [d.meta().variant for d in found]
        if len(set(variants)) < len(variants):
            raise AidbError(f"detector {name}: duplicate variants in {variants}")
        if variant is not None:
            found = [d for d in found if d.meta().variant == variant]
        if not found:
            raise AidbError(f"detector {name}: no variant {variant!r}, only {variants}")
        return found
