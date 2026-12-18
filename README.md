# aidbench

A benchmark for AI-generated text detectors: eval sets in one schema, tasks on them, a runner,
and submissions for a shared leaderboard.

```
pip install aidbench               # sources, tasks, runner, report
pip install "aidbench[detectors]"  # plus the bundled open detectors
```

Bundled detectors, both CPU only with no model:
- `zippy`: ZipPy's LZMA compression score;
- `slopscore`: EQ-Bench's slop-score (overused words and trigrams, "not X, but Y" patterns).

## Run and report

```
aidb list
aidb run --detector mesmer --version 4b -t gede -t editlens     # writes runs/mesmer-4b
aidb report runs/mesmer-4b
```

A run writes a submission folder: `submission.yml` and the readouts of each split it scored,
`<source>/<split>.parquet` with `sample_id`, `score`, `flag` and `amount`. To get on the
leaderboard, open a pull request with that folder.

## Your own detector

A module with one `Detector` class per version:

```python
import polars as pl
from aidbench.detector import Detector, DetectorMeta


class Mine(Detector):
    def meta(self) -> DetectorMeta:
        return DetectorMeta(
            version="base",
            repo="me/mine",
            revision="abc123",
            reference="https://...",
            license="mit",
            batch_size=32,
        )

    def load(self, device: str) -> None: ...

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        """`score` per row, higher is more AI; `flag` and `amount` when the model has them.
        `rows` has `source`, `split`, `sample_id` and `text`, never the labels."""
```

```
aidb run --detector mypkg.mine -t gede
```

## Your own data

A module with a `Source`: its `build` returns the rows in the schema (`sample_id`, `text`, `cls`
and the optional columns of `aidbench.schema.Schema`), its `tasks` say how they are scored.

```
aidb run --detector mesmer --sources mypkg.mydata -t mytask
```

## License

Apache-2.0. A detector submodule that copies upstream code carries the upstream license in its
own `LICENSE` file.
