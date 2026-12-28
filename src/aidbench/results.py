"""A detector variant's readouts on one split: `<detector>/<variant>/<source>/<split>.parquet`
under the results folder, next to a `.yml` stamp of what produced them."""

from pathlib import Path

import polars as pl
import yaml
from huggingface_hub import HfApi, snapshot_download
from pydantic import BaseModel

from aidbench.detector import Metadata
from aidbench.errors import AidbError

RESULTS_REPO = "aidbench/results"  # the official results, the latest per split


class Stamp(BaseModel, frozen=True):
    metadata: Metadata  # of the detector; the rest of its description is in the code
    source: str
    split: str
    revision: str | None  # the aidbench/data revision, null for a source built locally
    rows: int

    @property
    def detector(self) -> str:
        return self.metadata.detector

    @property
    def variant(self) -> str:
        return self.metadata.variant

    @property
    def version(self) -> int:
        return self.metadata.version

    def path(self, root: Path, suffix: str) -> Path:
        return root / self.detector / self.variant / self.source / f"{self.split}.{suffix}"

    def stale(self, fresh: Stamp) -> str | None:
        """Why readouts stamped `self` don't hold for `fresh`; None when they do."""
        if self.version != fresh.version:
            return f"version changed ({self.version} → {fresh.version})"
        if self.revision != fresh.revision:
            return f"data revision changed ({self.revision} → {fresh.revision})"
        if self.rows != fresh.rows:
            return f"data changed ({self.rows:,} → {fresh.rows:,} rows)"
        return None

    @staticmethod
    def load(path: Path) -> Stamp:
        return Stamp.model_validate(yaml.safe_load(path.read_text()))


class Readouts(BaseModel, frozen=True, arbitrary_types_allowed=True):
    stamp: Stamp
    frame: pl.DataFrame  # `sample_id`, `READOUTS` and the detector's own columns

    def save(self, root: Path) -> Path:
        """Writes the parquet, then the stamp; returns the stamp's path."""
        path = self.stamp.path(root, "yml")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.frame.write_parquet(self.stamp.path(root, "parquet"))
        path.write_text(yaml.safe_dump(self.stamp.model_dump(mode="json"), sort_keys=False))
        return path

    @staticmethod
    def load(path: Path) -> Readouts:
        """The readouts of a stamp file."""
        return Readouts(stamp=Stamp.load(path), frame=pl.read_parquet(path.with_suffix(".parquet")))

    @staticmethod
    def scan(folder: Path) -> list[Readouts]:
        """Every readouts under a folder: the results root, a detector or a variant."""
        if not folder.is_dir():
            raise AidbError(f"no results folder {str(folder)!r}")
        return [Readouts.load(path) for path in sorted(folder.rglob("*.yml"))]

    @staticmethod
    def fetch(revision: str | None = None) -> tuple[Path, str]:
        """`RESULTS_REPO` at a revision, the latest when None: its local folder and commit sha."""
        sha = HfApi().dataset_info(RESULTS_REPO, revision=revision).sha
        assert sha is not None
        return Path(snapshot_download(RESULTS_REPO, repo_type="dataset", revision=sha)), sha
