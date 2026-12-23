# aidbench

A benchmark for AI-generated text detectors: eval sets in one schema, tasks on them, a runner,
and submissions for a shared leaderboard.

```
pip install aidbench               # sources, tasks, runner, report, the classifiers
pip install "aidbench[detectors]"  # plus the libraries of the other bundled detectors
```

Bundled detectors:
- `zippy`: ZipPy's LZMA compression score, CPU only;
- `slopscore`: EQ-Bench's slop-score (overused words and trigrams, "not X, but Y" patterns), CPU
  only;
- sequence classifiers on the HF hub, each giving P(AI):
  - `rasbt`: ModernBERT-base trained on rasbt/human-vs-ai-50k;
  - `tmr`: RoBERTa-base trained on RAID;
  - `modernbert_detect`: ModernBERT-base trained on MAGE and RAID (Drayson et al.);
  - `vanguard`: ModernBERT-large (Team DACTYL, PAN-CLEF 2026);
  - `radar`: RoBERTa-large trained against a paraphraser (Hu et al., NeurIPS 2023);
  - `proselens`: ModernBERT-large (IdeaLens authors);
  - `fakespot`: Mozilla's RoBERTa-base, after its markdown cleanup;
  - `tabularis`: ModernBERT-base trained on RAID and six more sets;
  - `desklib`: DeBERTa-v3-large trained on RAID, a mean-pooling head;
- sequence classifiers with a score of their own, not P(AI):
  - `mage`: Longformer-base (Li et al., ACL 2024), after its own text cleanup;
  - `gpttrace`: Ettin-1B, the AI-minus-human logit margin;
  - `editlens`: RoBERTa-large and a QLoRA adapter on Llama-3.2-3B (Pangram, ICLR 2026), the
    expected bucket of AI editing as score and amount, no verdict;
  - `paratrace`: Qwen3-4B over overlapping windows, the expected AI share as score and amount;
  - `voi`: voi-slop-detect 4B and 380M (Voight-Kampff Labs, public older releases), the
    fraction of words a model changed as score and amount, a three-way verdict from its bands;
- `meld`: Ettin-1B with a prototype head over every token, a text's score the mean of its top
  tokens';
- `mesmer`: Qwen3.5 4B and 9B with a document head, a three-way verdict (AI-edited is mixed);
- token labellers, each giving `amount`, the share of AI characters:
  - `aidetector`: AI Detector 0.8B, Qwen3.5-0.8B over the text twice, AI at 60% AI characters;
  - `smaug`: Smaug E4B (Abacus.AI), Gemma 4 E4B with token and window heads, a three-way verdict;
  - `anagram`: Anagram 0.4B and 0.8B (Sun, Finlayson & Min), token labels and a CRF on its
    authors' own preprocessing, a three-way verdict.

A classifier subclasses `aidbench.classifier.Classifier` and gives its meta (weights,
temperature, precision, maximum length, cut, or None when its authors ship no verdict). It
overrides `clean(text)` when its authors preprocess the text, and `score(logits)` when its score
isn't P(AI).

A detector's folder has the LICENSE of its code: Apache-2.0, unless it vendors its authors'
code, which keeps theirs (`paratrace` and `mesmer` are CC BY-NC-SA 4.0). `anagram/runtime` is its
authors' inference code, unchanged; it states no license.

## Run and report

`aidb list` shows the sources, tasks and detectors. A run scores the splits of its tasks and
shows the results:

```
$ aidb run --detector slopscore -t wasitai
wasitai/test: loading aidbench/data@5ee5042
results/slopscore/base/wasitai/test: not scored yet, scoring
slopscore base: loading on cuda
scoring wasitai/test with slopscore base: 100%|██████████| 1561/1561 [00:03<00:00, 478text/s]

wasitai (wasitai/test, 389 human, 5 edited, 1,167 generated)

                     auroc  tpr@1%fpr             flagged
 detector   variant            edited  generated    human  edited  generated
 ───────────────────────────────────────────────────────────────────────────
 slopscore  base     0.669      0.000      0.082    0.023   0.000      0.160
```

A row per detector variant, a column per metric; a metric that differs by class has a column
per class (`cls`: human, edited, generated) under it. The rows are sorted by the task's lead
metric, its first column; in every other column the best three are in bold.

- `auroc`: the chance an AI row (edited or generated) outscores a human row.
- `tpr@1%fpr`: the share of AI rows above the cut that flags 1% of the task's humans.
- `flagged`: the share the detector's own verdict doesn't call human; on humans, its FPR.
- `f1`: macro-F1 of the three-way verdict (human, mixed, ai) against human, edited, generated;
  only for a detector whose meta has `mixed=True`, a dash for a binary one.

`aidb report` renders the leaderboard: every result of the HF dataset `aidbench/results`, side by
side (`--revision <sha>` for a past commit), or those of the local folders it is given;
`--format markdown` prints the tables for a pull request or a README.

A run uses the first GPU, or the CPU when there is none (`ACCELERATE_USE_CPU=1` forces it). On
more GPUs, a copy of the model on each scores its share of the batches, with the same
readouts:

```
accelerate launch --num_processes 2 -m aidbench run --detector desklib -t wasitai
```

## Results

A run writes the readouts of each split it scores into `results/`, a local cache:

```
results/slopscore/base/wasitai/test.parquet   # sample_id, score, verdict, amount
results/slopscore/base/wasitai/test.yml       # the detector's meta, the data revision, rows
```

The next run reuses them while they are current: same detector `version` and same data (revision
and row count). Otherwise it scores the split again and overwrites it; `--rescore` forces that.
Nothing but `version` is checked of the detector: a change that alters the readouts must bump it.

The official results are the HF dataset `aidbench/results`, in the same layout, the latest per
split; its history keeps the older ones. A leaderboard is reproduced by an aidbench commit and a
commit of `aidbench/results`, which `aidb report` prints under its tables. `aidb report` shows a
result scored by another `version` than the code's flagged with †, and skips one scored on other
data than the source pins.

Maintainers publish a bundled detector's results after a run (needs write access):

```
hf upload aidbench/results results/slopscore slopscore --repo-type dataset
```

and add the run's config (`<detector>-<variant>`) and split (the source) to the `aidbench/results`
card.

## Your own detector

A module with one `Detector` class per variant:

```python
import polars as pl
import torch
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
            mixed=False,  # True when its verdict can say mixed
        )

    def load(self, device: torch.device) -> None: ...

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        """`score` per row, higher is more AI; `verdict` (human, mixed or ai) and `amount`
        when the model has them.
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
snapshot equals a fresh build, so a forgotten upload or a wrong sha fails there. Plain `pytest`
skips the bundled detectors with weights; `pytest -m detectors` loads each on CPU and scores two
rows. CI runs `ruff`, `ty check` and `pytest -m "not network and not detectors"` on every PR and
push to `main`. To release, tag a commit on `main` as `vX.Y.Z` and push the tag: the version is the
tag, and the release workflow runs the same checks, publishes the wheel and sdist to PyPI and
creates the GitHub release with generated notes.

## License

Apache-2.0. A detector submodule that copies upstream code carries the upstream license in its
own `LICENSE` file.
