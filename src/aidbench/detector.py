"""A detector: its settings in a pydantic meta, and its readouts for a batch of rows."""

import importlib
import inspect
import pkgutil
from abc import ABC, abstractmethod

import polars as pl
import torch
from pydantic import BaseModel

import aidbench.detectors
from aidbench.errors import AidbError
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
    repo: str | None  # the weights on HF
    revision: str | None  # the weights revision
    reference: str  # a paper or a model card
    license: str  # of the weights
    batch_size: int
    mixed: bool  # whether its verdict can say mixed; a binary one says only human or ai


class Detector(ABC):
    @abstractmethod
    def meta(self) -> DetectorMeta: ...

    @abstractmethod
    def load(self, device: torch.device) -> None:
        """Loads the model on this process's device; under `accelerate launch` every GPU holds a
        copy. Imports of the detector's own libraries go here, so listing detectors stays cheap."""

    @abstractmethod
    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        """`READOUTS` per row of `INPUTS`, in order; `verdict` and `amount` may be left out."""

    def name(self) -> str:
        """Its module: `mesmer` for `aidbench.detectors.mesmer`, the full path for any other."""
        return type(self).__module__.removeprefix(f"{PACKAGE}.")

    @staticmethod
    def bundled() -> list[str]:
        return [m.name for m in pkgutil.iter_modules(aidbench.detectors.__path__)]

    @staticmethod
    def find(name: str, variant: str | None) -> list[Detector]:
        """The detectors of a module, `aidbench.detectors.<name>` for a bare name; one variant
        if given."""
        path = name if "." in name else f"{PACKAGE}.{name}"
        try:
            module = importlib.import_module(path)
        except ModuleNotFoundError as e:
            if e.name is None or not f"{path}.".startswith(f"{e.name}."):
                raise  # a dependency of the module is missing, not the module
            bundled = ", ".join(Detector.bundled())
            raise AidbError(f"no detector {name!r}; bundled: {bundled}, or a dotted path") from e
        found = [
            cls()
            for cls in vars(module).values()
            if inspect.isclass(cls)
            and issubclass(cls, Detector)
            and cls.__module__ == module.__name__
            and not inspect.isabstract(cls)
        ]
        variants = [d.meta().variant for d in found]
        if len(set(variants)) < len(variants):
            raise AidbError(f"detector {name}: duplicate variants in {variants}")
        if variant is not None:
            found = [d for d in found if d.meta().variant == variant]
        if not found:
            raise AidbError(f"detector {name}: no variant {variant!r}, only {variants}")
        return found
