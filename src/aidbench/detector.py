"""A detector: its description in a pydantic model, and its readouts for a batch of texts."""

from abc import ABC, abstractmethod
from datetime import date
from importlib.metadata import version as package_version
from typing import Literal

import polars as pl
import torch
from pydantic import BaseModel

import aidbench.detectors
from aidbench.errors import AidbError
from aidbench.scan import Scan
from aidbench.schema import Schema

PACKAGE = "aidbench.detectors"
READOUTS = pl.Schema(
    {
        "score": pl.Float32,  # ranks texts, higher is more AI
        "verdict": Schema.VERDICT,  # its own verdict; a binary one says human or ai
        "amount": pl.Float32,  # its predicted share of AI text; null when it has none
    }
)


class Metadata(BaseModel, frozen=True):
    """What a stamp keeps of the detector that scored its readouts."""

    detector: str  # its name: `mesmer`, or a dotted path
    variant: str
    version: int
    mixed: bool  # read by the metrics of a three-way verdict
    aidbench: str  # the package version that scored them, recorded only


class Link(BaseModel, frozen=True):
    kind: Literal["paper", "report", "blog", "code", "demo"]
    url: str
    title: str = ""  # of a paper, its authors and venue: "Hu et al., NeurIPS 2023"


class Desc(BaseModel, frozen=True):
    """A detector variant as the code has it: what scores, and what a page says of it."""

    variant: str  # the flavour: a model size, a compression engine
    version: int  # of the implementation: bump it when a change alters the readouts
    name: str = ""  # as a table prints it: "MELD v9.1"; empty: its module and variant
    size: str | None = None  # of the model as its authors name it: "9B", "380M"; None: no model
    repo: str | None = None  # the weights on HF
    revision: str | None = None  # the weights revision
    base: str | None = None  # the model it was trained from, on HF
    # the day (UTC) the weight files at `revision` were committed, not the day of the revision
    released: date | None = None
    license: str = ""  # of the weights
    links: list[Link] = []  # its papers, reports, posts and code
    batch_size: int
    mixed: bool = False  # whether its verdict can say mixed; a binary one says only human or ai


class Detector[B](ABC):  # B: what its `prepare` hands to its `predict`
    @abstractmethod
    def desc(self) -> Desc: ...

    def metadata(self) -> Metadata:
        desc = self.desc()
        return Metadata(
            detector=self.name(),
            variant=desc.variant,
            version=desc.version,
            mixed=desc.mixed,
            aidbench=package_version("aidbench"),
        )

    @abstractmethod
    def load(self, device: torch.device) -> None:
        """Loads the model on this process's device; under `accelerate launch` every GPU holds a
        copy. Imports of the detector's own libraries go here, so listing detectors stays cheap."""

    @abstractmethod
    def prepare(self, texts: list[str]) -> B:
        """A batch of texts as `predict` reads it, made in a loader process: no GPU, no polars."""

    @abstractmethod
    def predict(self, batch: B) -> pl.DataFrame:
        """`READOUTS` per text of a `prepare` answer, its tensors on the device, and `columns`."""

    @staticmethod
    def binary(ai: pl.Expr) -> pl.Expr:
        """The verdict of a detector that says ai where `ai` holds and human elsewhere."""
        return pl.when(ai).then(pl.lit("ai")).otherwise(pl.lit("human"))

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
        variants = [d.desc().variant for d in found]
        if len(set(variants)) < len(variants):
            raise AidbError(f"detector {name}: duplicate variants in {variants}")
        if variant is not None:
            found = [d for d in found if d.desc().variant == variant]
        if not found:
            raise AidbError(f"detector {name}: no variant {variant!r}, only {variants}")
        return found
