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

`aidb list` shows the sources, tasks and detectors. A run scores the splits of its tasks and
shows the results:

```
$ aidb run --detector slopscore -t wasitai --device cpu
slopscore base: loading on cpu
wasitai/test: building from wasitaigeneratedcom/ai-detector-benchmark-2026-09@aa4757f
scoring wasitai/test with slopscore base: 100%|██████████| 1561/1561 [00:03<00:00, 478text/s]
wrote runs/slopscore-base

wasitai (wasitai/test): Texts from 66 generators and 7 humanizers with three vendors' verdicts

                     slopscore base
  group       rows     recall@1%fpr   flag_rate
 ───────────────────────────────────────────────
  human        389                —       0.023
  ai           746            0.109       0.174
  ai_edited      5            0.000       0.000
  humanized    421            0.036       0.135

recall@1%fpr: share of AI rows scored above the cut that flags 1% of human rows
flag_rate: share the detector's own verdict flags; on human rows, its false positive rate
```

`aidb report runs/slopscore-base runs/zippy-lzma` puts several runs side by side;
`--format markdown` prints the tables for a pull request or a README.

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
