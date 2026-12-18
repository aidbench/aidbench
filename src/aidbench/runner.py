"""Scores the splits of some tasks with one detector."""

import logging
from importlib.metadata import version as package_version

import polars as pl
from tqdm import tqdm

from aidbench.catalog import Catalog
from aidbench.detector import INPUTS, READOUTS, Detector
from aidbench.source import Source
from aidbench.submission import Submission

log = logging.getLogger(__name__)


class Runner:
    def __init__(self, detector: Detector, catalog: Catalog, revision: str, device: str) -> None:
        self.detector = detector
        self.catalog = catalog
        self.revision = revision  # of the data repo, for cached sources
        self.device = device

    def run(self, tasks: list[str]) -> Submission:
        found = [self.catalog.task(name) for name in tasks]
        splits = {(source.meta().name, task.split) for source, task in found}
        log.info(f"{self.detector.name()} {self.detector.meta().version}: loading on {self.device}")
        self.detector.load(self.device)
        readouts, revisions = {}, {}
        for name, split in sorted(splits):
            source = self.catalog.source(name)
            readouts[f"{name}/{split}"] = self.readouts(source, split)
            revisions[f"{name}/{split}"] = self.revision if source.meta().cached else None
        meta = self.detector.meta()
        return Submission(
            detector=self.detector.name(),
            version=meta.version,
            tasks=tasks,
            aidbench=package_version("aidbench"),
            meta=meta.model_dump(mode="json"),
            splits=revisions,
            readouts=readouts,
        )

    def readouts(self, source: Source, split: str) -> pl.DataFrame:
        """`sample_id` and `READOUTS` of a split, scored in length-sorted batches."""
        name = source.meta().name
        inputs = (
            source.load(split, self.revision)
            .select(source=pl.lit(name), split=pl.lit(split), sample_id="sample_id", text="text")
            .cast(INPUTS)
        )
        order = inputs["text"].str.len_bytes().arg_sort()
        size = self.detector.meta().batch_size
        desc = f"scoring {name}/{split} with {self.detector.name()} {self.detector.meta().version}"
        parts = []
        with tqdm(total=len(inputs), desc=desc, unit="text") as bar:
            for start in range(0, len(inputs), size):
                batch = inputs[order[start : start + size]]
                parts.append(self.check(self.detector.predict(batch), len(batch)))
                bar.update(len(batch))
        scored = pl.concat(parts).insert_column(0, inputs["sample_id"].gather(order))
        return scored.with_columns(row=order).sort("row").drop("row")

    def check(self, out: pl.DataFrame, n: int) -> pl.DataFrame:
        """A `predict` answer for `n` rows as `READOUTS`; `flag` and `amount` may be absent."""
        undeclared = [c for c in out.columns if c not in READOUTS]
        if "score" not in out.columns or undeclared or len(out) != n:
            raise ValueError(
                f"{self.detector.name()}: predict must give a score per row ({n}), "
                f"gave {len(out)} rows of {out.columns}"
            )
        nulls = [pl.lit(None, t).alias(c) for c, t in READOUTS.items() if c not in out.columns]
        return out.with_columns(nulls).select(READOUTS.names()).cast(READOUTS)
