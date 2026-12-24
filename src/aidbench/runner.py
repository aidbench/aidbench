"""Scores the splits of some tasks with one detector, reusing the current readouts."""

import logging
import os
from importlib.metadata import version as package_version
from pathlib import Path

import polars as pl
from accelerate import PartialState
from accelerate.utils import gather_object, send_to_device
from torch.utils.data import DataLoader
from tqdm import tqdm

from aidbench.catalog import Catalog
from aidbench.detector import READOUTS, Detector
from aidbench.results import Readouts, Stamp
from aidbench.schema import Schema
from aidbench.source import Source

REQUIRED = pl.Schema({"score": READOUTS["score"]})  # of a `predict` answer; the rest may be absent
OPTIONAL = pl.Schema({c: t for c, t in READOUTS.items() if c not in REQUIRED})
log = logging.getLogger(__name__)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # the loader processes are forked


class Runner:
    def __init__(
        self,
        detector: Detector,
        catalog: Catalog,
        results: Path | None = None,
        rescore: bool = False,
        state: PartialState | None = None,
        workers: int = 8,
    ) -> None:
        reserved = [c for c in detector.columns() if c in READOUTS or c == "sample_id"]
        if reserved:
            raise ValueError(f"{detector.name()}: its own columns can't be named {reserved}")
        self.detector = detector
        self.catalog = catalog
        self.results = results  # where readouts are stored and reused; None: scored every time
        self.rescore = rescore  # even the splits whose readouts are current
        # this process among those of `accelerate launch`, or the only one
        self.state = state or PartialState()
        self.workers = workers  # loader processes per rank preparing batches ahead; 0: none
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
            with self.state.main_process_first():  # a build or a download runs once
                rows = source.load(split)
            fresh = self.stamp(source, split, len(rows))
            path = fresh.path(self.results or Path(), "yml")  # with no folder, a label only
            # all ranks read it before this split's gather, main writes after: they decide alike
            reason = (
                "no results folder"
                if self.results is None
                else "rescore"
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
                ranks = self.state.num_processes
                where = f"{ranks} processes, a copy each" if ranks > 1 else self.state.device
                log.info(f"{self.label}: loading on {where}")
                with self.state.main_process_first():  # its weights download once
                    self.detector.load(self.state.device)  # ty: ignore[invalid-argument-type]
                self.loaded = True
            readouts = Readouts(stamp=fresh, frame=self.readouts(rows, name, split))
            if self.results is not None and self.state.is_main_process:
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
        """`sample_id`, `READOUTS` and the detector's own columns of a split's rows, each rank
        scoring every Nth batch."""
        texts = rows["text"].to_list()  # plain strings: a forked loader process can't call polars
        order = rows["text"].str.len_bytes().arg_sort()
        size = self.detector.meta().batch_size
        batches = [order[start : start + size] for start in range(0, len(rows), size)]
        ranks, device = self.state.num_processes, self.state.device
        mine = batches[self.state.process_index :: ranks]
        workers = min(self.workers, len(mine))
        loader = DataLoader(
            [[texts[i] for i in batch] for batch in mine],  # ty: ignore[invalid-argument-type]
            batch_size=None,  # an item is a batch already
            collate_fn=self.detector.prepare,  # called on an item where it is read: in a worker
            num_workers=workers,
            prefetch_factor=4 if workers else None,
            multiprocessing_context="fork" if workers else None,  # they inherit what `load` made
            pin_memory=device.type == "cuda",  # ty: ignore[missing-union-attribute]
        )
        desc = f"scoring {source}/{split} with {self.label}"
        main = self.state.is_main_process
        parts = []
        with tqdm(total=len(rows), desc=desc, unit="text", disable=not main) as bar:
            for step, (batch, prepared) in enumerate(zip(mine, loader, strict=True)):
                prepared = send_to_device(prepared, device, non_blocking=True)
                out = self.check(self.detector.predict(prepared), len(batch))
                out = out.insert_column(0, rows["sample_id"].gather(batch))
                parts.append(out.with_columns(row=batch))
                # the main bar counts every rank's batch of this step
                bar.update(sum(len(b) for b in batches[step * ranks : (step + 1) * ranks]))
        return pl.concat(gather_object(parts)).sort("row").drop("row")

    def check(self, out: pl.DataFrame, n: int) -> pl.DataFrame:
        """A `predict` answer for `n` rows as `READOUTS` and the detector's own columns."""
        name = self.detector.name()
        if len(out) != n:
            raise ValueError(f"{name}: predict must give a row per text ({n}), gave {len(out)}")
        try:
            out = Schema.conform(out, REQUIRED, OPTIONAL, self.detector.columns())
        except ValueError as e:
            raise ValueError(f"{name}: predict gave a wrong frame; {e}") from None
        if not self.detector.meta().mixed and (out["verdict"] == "mixed").any():
            raise ValueError(f"{name}: says mixed, but its meta has mixed=False")
        return out
