"""Scores the splits of some tasks with one detector, reusing the current readouts."""

import logging
from importlib.metadata import version as package_version
from pathlib import Path

import polars as pl
from tqdm import tqdm

from aidbench.catalog import Catalog
from aidbench.detector import INPUTS, READOUTS, Detector
from aidbench.results import Readouts, Stamp
from aidbench.source import Source

log = logging.getLogger(__name__)


class Runner:
    def __init__(
        self,
        detector: Detector,
        catalog: Catalog,
        device: str,
        results: Path,
        rescore: bool,
    ) -> None:
        self.detector = detector
        self.catalog = catalog
        self.device = device
        self.results = results
        self.rescore = rescore  # even the splits whose readouts are current
        self.label = f"{detector.name()} {detector.meta().variant}"
        self.loaded = False

    def run(self, tasks: list[str]) -> list[Readouts]:
        """The readouts of every split the tasks read: stored ones when current, else scored
        and saved, a split at a time; the model loads only when a split needs scoring."""
        found = [self.catalog.task(name) for name in tasks]
        splits = sorted({(source.meta().name, task.split) for source, task in found})
        out = []
        for name, split in splits:
            source = self.catalog.source(name)
            rows = source.load(split)
            fresh = self.stamp(source, split, len(rows))
            path = fresh.path(self.results, "yml")
            reason = (
                "--rescore"
                if self.rescore
                else "not scored yet"
                if not path.exists()
                else Stamp.load(path).stale(fresh)
            )
            if reason is None:
                log.info(f"{path.with_suffix('')}: current, reusing {fresh.rows:,} readouts")
                out.append(Readouts.load(path))
                continue
            log.info(f"{path.with_suffix('')}: {reason}, scoring")
            if not self.loaded:
                log.info(f"{self.label}: loading on {self.device}")
                self.detector.load(self.device)
                self.loaded = True
            readouts = Readouts(stamp=fresh, frame=self.readouts(rows, name, split))
            readouts.save(self.results)
            out.append(readouts)
        return out

    def stamp(self, source: Source, split: str, rows: int) -> Stamp:
        meta, snapshot = self.detector.meta(), source.meta().snapshot
        return Stamp(
            detector=self.detector.name(),
            variant=meta.variant,
            # a field added with a default that keeps the old readouts leaves stamps current
            meta=meta.model_dump(mode="json", exclude_defaults=True),
            source=source.meta().name,
            split=split,
            revision=snapshot.revision if snapshot else None,
            rows=rows,
            aidbench=package_version("aidbench"),
        )

    def readouts(self, rows: pl.DataFrame, source: str, split: str) -> pl.DataFrame:
        """`sample_id` and `READOUTS` of a split's rows, scored in length-sorted batches."""
        inputs = rows.select(
            source=pl.lit(source), split=pl.lit(split), sample_id="sample_id", text="text"
        ).cast(INPUTS)
        order = inputs["text"].str.len_bytes().arg_sort()
        size = self.detector.meta().batch_size
        desc = f"scoring {source}/{split} with {self.label}"
        parts = []
        with tqdm(total=len(inputs), desc=desc, unit="text") as bar:
            for start in range(0, len(inputs), size):
                batch = inputs[order[start : start + size]]
                parts.append(self.check(self.detector.predict(batch), len(batch)))
                bar.update(len(batch))
        scored = pl.concat(parts).insert_column(0, inputs["sample_id"].gather(order))
        return scored.with_columns(row=order).sort("row").drop("row")

    def check(self, out: pl.DataFrame, n: int) -> pl.DataFrame:
        """A `predict` answer for `n` rows as `READOUTS`; `verdict` and `amount` may be absent."""
        undeclared = [c for c in out.columns if c not in READOUTS]
        if "score" not in out.columns or undeclared or len(out) != n:
            raise ValueError(
                f"{self.detector.name()}: predict must give a score per row ({n}), "
                f"gave {len(out)} rows of {out.columns}"
            )
        nulls = [pl.lit(None, t).alias(c) for c, t in READOUTS.items() if c not in out.columns]
        out = out.with_columns(nulls).select(READOUTS.names()).cast(READOUTS)
        if not self.detector.meta().mixed and (out["verdict"] == "mixed").any():
            raise ValueError(f"{self.detector.name()}: says mixed, but its meta has mixed=False")
        return out
