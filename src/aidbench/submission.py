"""A detector's readouts on some tasks: `submission.yml` and a `<source>/<split>.parquet` each."""

from pathlib import Path

import polars as pl
import yaml
from pydantic import BaseModel, Field, JsonValue

FILE = "submission.yml"


class Submission(BaseModel, arbitrary_types_allowed=True):
    detector: str
    version: str
    tasks: list[str]
    aidbench: str  # the package version that scored them
    meta: dict[str, JsonValue]  # the detector's meta, frozen once published
    splits: dict[str, str | None]  # "<source>/<split>" -> its data revision, null when built
    readouts: dict[str, pl.DataFrame] = Field(exclude=True)  # "<source>/<split>" -> readouts

    def save(self, out: Path) -> Path:
        """Writes the folder `out/<detector>-<version>`."""
        folder = out / f"{self.detector}-{self.version}"
        for split, readouts in self.readouts.items():
            path = folder / f"{split}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            readouts.write_parquet(path)
        (folder / FILE).write_text(yaml.safe_dump(self.model_dump(), sort_keys=False))
        return folder

    @staticmethod
    def load(folder: Path) -> Submission:
        raw = yaml.safe_load((folder / FILE).read_text())
        readouts = {split: pl.read_parquet(folder / f"{split}.parquet") for split in raw["splits"]}
        return Submission.model_validate({**raw, "readouts": readouts})
