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
wasitai/test: building from wasitaigeneratedcom/ai-detector-benchmark-2026-09@aa4757f
results/slopscore/base/wasitai/test: not scored yet, scoring
slopscore base: loading on cpu
scoring wasitai/test with slopscore base: 100%|██████████| 1561/1561 [00:03<00:00, 478text/s]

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

`aidb report` puts every result side by side, or those of the folders it is given;
`--format markdown` prints the tables for a pull request or a README.

## Results

A run writes the readouts of each split it scores into `results/`, the official results:

```
results/slopscore/base/wasitai/test.parquet   # sample_id, score, flag, amount
results/slopscore/base/wasitai/test.yml       # the detector's meta, the data revision, rows
```

The next run reuses them while they are current: same detector meta and same data (revision and
row count). Otherwise it scores the split again and overwrites it; `--rescore` forces that. A
change that alters the readouts must bump the detector's `version`. To get on the leaderboard,
commit your `results/<detector>/<variant>` folder and open a pull request.

## Your own detector

A module with one `Detector` class per variant:

```python
import polars as pl
from aidbench.detector import Detector, DetectorMeta


class Mine(Detector):
    def meta(self) -> DetectorMeta:
        return DetectorMeta(
            variant="base",
            version=1,  # bump it when a change alters the readouts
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
A source without a `snapshot` in its meta is built from upstream on every load.

```
aidb build mydata --sources mypkg.mydata                    # rows per class
aidb run --detector mesmer --sources mypkg.mydata -t mytask
```

## Publishing a source

The bundled sources load from the HF dataset `aidbench/data` at the commit their meta pins
(`snapshot=Snapshot(repo="aidbench/data", revision="<sha>")`), so users skip the build. After a
change to a source's `build`:

```
aidb build wasitai --out ../aidbench-data                        # writes wasitai/test.parquet
hf upload aidbench/data ../aidbench-data . --repo-type dataset   # needs write access
```

then pin the new commit in the source's snapshot. `pytest -m network` checks that every pinned
snapshot equals a fresh build, so a forgotten upload or a wrong sha fails there.

## License

Apache-2.0. A detector submodule that copies upstream code carries the upstream license in its
own `LICENSE` file.
