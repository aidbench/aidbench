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
- `wizard_boxer`: ModernBERT-base over 300-word windows (Ben Recht's open take on Pangram's recipe),
  P(AI) of a text's second highest window, the highest of one or two;
- `meld`: Ettin-1B with a prototype head over every token, a text's score the mean of its top
  tokens';
- `mesmer`: Qwen3.5 4B and 9B with a document head, a three-way verdict (AI-edited is mixed);
- `openpangram`: OpenPangram 2B and 0.8B, an open reproduction of Pangram 4 on Qwen3.5 over the text
  twice, the degree of AI involvement as score and amount, a three-way verdict;
- `ecoslop`: EcoSlop-9B by [EcoGPT](https://ecogpt.com)
  ([ecogpt/dualdet-v3-9b](https://huggingface.co/ecogpt/dualdet-v3-9b)), Qwen3.5-9B with a LoRA
  and two calibrated heads, a three-way verdict;
- token labellers, each giving `amount`, the share of AI characters:
  - `aidetector`: AI Detector 0.8B, Qwen3.5-0.8B over the text twice, AI at 60% AI characters;
  - `smaug`: Smaug E4B (Abacus.AI), Gemma 4 E4B with token and window heads, a three-way verdict;
  - `anagram`: Anagram 0.4B and 0.8B (Sun, Finlayson & Min), token labels and a CRF on its
    authors' own preprocessing, a three-way verdict.

A classifier subclasses `aidbench.classifier.Classifier` and gives its description (weights,
temperature, precision, maximum length, cut, or None when its authors ship no verdict). It
overrides `clean(text)` when its authors preprocess the text, and `score(logits)` when its score
isn't P(AI).

A detector's folder has the LICENSE of its code: Apache-2.0, unless it vendors its authors'
code, which keeps theirs (`paratrace` and `mesmer` are CC BY-NC-SA 4.0, `ecoslop` is under the
EcoGPT Attribution License). `anagram/runtime` is its authors' inference code, unchanged; it
states no license.

## Run and report

`aidb list` shows the sources, tasks and detectors. A run scores the splits of its tasks and
shows the results:

```
$ aidb run --detector slopscore -t wasitai
wasitai/test: loading aidbench/data@5ee5042
results/slopscore/base/wasitai/test: not scored yet, scoring
slopscore base: loading on cuda
scoring wasitai/test with slopscore base: 100%|██████████| 1561/1561 [00:03<00:00, 478text/s]

slopscore base, tpr@1%fpr: the AI above the cut that flags 1% of the humans

 eval set  human  tpr@1%fpr  edited  generated  auroc
 ────────────────────────────────────────────────────
 wasitai     389      0.082   0.000      0.082  0.669

slopscore base, flagged, humans: the humans its own verdict flags

 eval set  human  flagged
 ────────────────────────
 wasitai     389    0.023
```

`aidb report results/slopscore` shows a detector on every eval set it has readouts for: a few
tables per variant, a row per eval set (a task). `results/slopscore/base` shows one variant.

- `tpr@1%fpr`: the share of AI rows scored above the cut that flags 1% of the set's humans, of
  all of them and by class (`cls`: edited, generated). Next to it, the set's humans and
  `auroc`, the chance an AI row outscores a human row, which most detectors saturate.
- `tpr@5%fpr`: the same at 5%, for the sets with too few humans for a 1% cut.
- `bypass`: on humanized AI text, 1 - the mean AI share the detector gives it.
- `flagged, sets without humans`: the share of AI rows the detector's own verdict doesn't call
  human, on the sets that are all AI.
- `flagged, humans`: the share of humans its verdict flags, its FPR, on every set with humans.

A set is in the table of its task's lead metric, and in the `flagged` tables when the detector
has a verdict. A dash is a class the set doesn't have. The task's other metrics (`f1`, the
macro-F1 of a three-way verdict; `spearman_amount`; a set's own) are not shown: `--out DIR`
writes every number to `DIR/report.json`. `--format markdown` prints the tables for a pull
request or a README.

`aidb leaderboard` ranks the detectors of the HF dataset `aidbench/results` (`--revision <sha>`
for a past commit), or of a local results folder, a row per variant:

```
$ aidb leaderboard results
                                                               ±         tpr@1%fpr  tpr@1%fpr  flagged  flagged    flagged
 detector           size  tpr@1%fpr      ±  tpr@5%fpr  tpr@5%fpr  auroc  generated     edited    human       ai  humanized     f1
 ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 EcoSlop-9B           9B      0.914  0.002      0.926      0.002  0.971      0.969      0.810    0.027    0.901      0.722  0.533
 MELD v9.1            1B      0.903  0.003      0.898      0.020  0.973      0.966      0.776    0.007    0.847      0.195      —
 Mesmer 9B            9B      0.894  0.018      0.924      0.008  0.973      0.947      0.805    0.012    0.911      0.489  0.701
 VibeFlow AI Slop     4B      0.881  0.003      0.919      0.002  0.971      0.953      0.764    0.006    0.844      0.361  0.551
 ...
 ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 sets                            15                20                20         14         10       26       23          2     20
```

A row is named and sized as the code describes its variant (`aidb list` shows the detector and
variant behind a name): `size` is the model's size as its authors name it, a dash without a
model. A variant the code doesn't have goes by its detector and variant, without a size.

A column is the mean over the eval sets placed in it, each set weighing the same; the last row
counts them. A task states its place in the code, its `leaderboard`, and `aidb list` shows it:
`fpr1` or `fpr5` for a set with a cut on its own humans, `human` or `ai` for one that counts by
the flag rate of those rows alone, `humanizer` for humanizer rewrites. A set without a place has
its board and is in no column: beemo and wildoutlines, whose humans are not reliably human. A
variant without readouts of one of a column's sets has a dash in the column.

- `tpr@1%fpr`, the sort: of all AI rows, on the `fpr1` sets, those with humans enough for a 1%
  cut. `±` is its standard error from the sampling of rows (the humans that set each cut, the
  AI rows above it), not from the choice of sets: variants closer than that are not told apart.
- `tpr@5%fpr` and `auroc`: on the `fpr1` and `fpr5` sets, the small ones included.
  `± tpr@5%fpr` is the standard error of the first, as `±` is of `tpr@1%fpr`.
- `tpr@1%fpr generated` and `edited`: of one class, on the `fpr1` sets with at least 100 rows
  of it.
- `flagged human`, `ai`, `humanized`: the share its own verdict doesn't call human, of the
  humans (the `fpr1`, `fpr5` and `human` sets), of the AI rows (the `fpr1`, `fpr5` and `ai`
  sets), and of the AI rows of the `humanizer` sets.
- `f1`: the macro-F1 of a three-way verdict (human, mixed, ai) against the row's class, on the
  `fpr1` and `fpr5` sets. A dash is a detector whose verdict is only human or ai.

A run uses the first GPU, or the CPU when there is none (`ACCELERATE_USE_CPU=1` forces it). On
more GPUs, a copy of the model on each scores its share of the batches, with the same
readouts:

```
accelerate launch --num_processes 2 -m aidbench run --detector desklib -t wasitai
```

The texts are cleaned and tokenized ahead of the GPU by 8 processes per GPU; `--workers` sets
their number, and 0 does that work in the scoring process.

## Results

A run writes the readouts of each split it scores into `results/`, a local cache:

```
results/slopscore/base/wasitai/test.parquet   # sample_id, score, verdict, amount
results/slopscore/base/wasitai/test.yml       # the detector's metadata, the data revision, rows
```

The `.yml` keeps little of the detector: its name, variant and `version`, whether its verdict can
say mixed, and the aidbench version that scored. The rest of its description is in the code.

The next run reuses them while they are current: same detector `version` and same data (revision
and row count). Otherwise it scores the split again and overwrites it; `--rescore` forces that.
Nothing but `version` is checked of the detector: a change that alters the readouts must bump it.

The official results are the HF dataset `aidbench/results`, in the same layout, the latest per
split; its history keeps the older ones. A leaderboard is reproduced by an aidbench commit and a
commit of `aidbench/results`, which `aidb leaderboard` prints under its table. A result scored by
another `version` than the code's is marked with †, and one scored on other data than the source
pins is skipped.

Maintainers publish a bundled detector's results after a run (needs write access):

```
hf upload aidbench/results results/slopscore slopscore --repo-type dataset
```

and add the run's config (`<detector>-<variant>`) and split (the source) to the `aidbench/results`
card.

## Website

`aidb site` writes the leaderboard, each variant's report and each task's board to
`site/src/data/site.json`, from `aidbench/results` or a local results folder, as
`aidb leaderboard` reads them. The Astro project in `site/` renders it as static pages without
scripts:

- the leaderboard, under what the site holds, and over a chart of the detectors by size and
  score, a line through those that no smaller one outscores
- `detector/`: the variants, and `detector/<detector>/<variant>/`: a variant's report, a row per
  eval set
- `dataset/`: the datasets, and `dataset/<source>/`: where one is from and its eval sets
- `dataset/<source>/<task>/`: an eval set's board, a row per variant, with the metrics the task
  reports, each by the classes of its rows, ranked by the task's lead metric; above it, where
  the set counts on the leaderboard
- `methodology/` and `submit/`: not written yet

```
aidb site                       # site/src/data/site.json
npm --prefix site install       # once
npm --prefix site run build     # site/dist
npm --prefix site run preview   # http://localhost:4321
```

The JSON holds each cell as text. A score, an AUROC or an F1, is as `aidb` prints it; a share
has four places, one more than the terminal, and a page shows it as a percentage to two by
moving its point: `0.8403` as `84.03%`. The leaderboard tints a cell by its
rank in its column, blue for the better half and red for the worse.

The `Site` workflow publishes the pages to GitHub Pages on a push to main. An upload to
`aidbench/results` triggers nothing here: run it by hand after one, `gh workflow run site.yml`.

## Your own detector

A module with one `Detector` class per variant:

```python
import polars as pl
import torch
from aidbench import Desc, Detector


class Mine(Detector[dict[str, torch.Tensor]]):  # what its prepare hands to its predict
    def desc(self) -> Desc:
        return Desc(
            variant="base",
            version=1,  # bump it when a change alters the readouts
            batch_size=32,
            mixed=False,  # True when its verdict can say mixed
        )

    def load(self, device: torch.device) -> None: ...

    def prepare(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """What `predict` needs of a batch of texts: cleaned, tokenized, padded."""

    def predict(self, batch: dict[str, torch.Tensor]) -> pl.DataFrame:
        """`score` per text, higher is more AI; `verdict` (human, mixed or ai) and `amount`
        when the model has them."""
```

```
aidb run --detector mypkg.mine -t gede
```

A batch is scored in two steps, so the CPU prepares the next batches while the GPU runs one:

- `prepare` runs in a process forked after `load`, so it reads what `load` set up (a tokenizer,
  a cleaner) and must leave the GPU and polars alone. It returns what it likes: tensors, numpy
  arrays, plain values, nested in dicts, tuples and lists. Token-sized data goes in tensors or
  arrays, not in Python lists.
- `predict` gets that back with its tensors on the device and runs the model.

The rest of a `Desc` is what the leaderboard and a detector's page say of it: `name` as a table
prints it ("MELD v9.1"), `size` as its authors name it ("9B"), `repo` and `revision` of the
published weights, `base` it was trained from, `released` (the day those weights were
committed), `license`, and `links` to its papers, reports, posts and code. A detector of your
own can leave them out: it goes by its module and variant.

A detector can keep columns of its own next to the readouts, such as the values of its heads: it
declares them in `columns()` and `predict` returns them. The results store them, and a metric
of yours can read them.

## Your own data

A module with a `Source`: its `build` returns the rows as a polars frame in the schema
(`sample_id`, `text`, `cls` and the optional columns of `aidbench.Schema`), its `tasks` say how
they are scored and where each counts on a leaderboard. A source without a `snapshot` in its
meta is built on every load.

```
aidb build mydata --sources mypkg.mydata                    # rows per class
aidb run --detector mesmer --sources mypkg.mydata -t mytask
```

## As a library

The CLI is a caller of the same objects, wired by name. In your own code you build them
yourself: a catalog of sources, a detector, a runner and a report.

```python
from pathlib import Path

import polars as pl
from aidbench import Catalog, Local, Report, Runner, Task
from aidbench.metrics.auroc import Auroc
from aidbench.metrics.flagged import Flagged
from aidbench.metrics.macro_f1 import MacroF1
from aidbench.metrics.tpr_at_fpr import TprAtFpr

catalog = Catalog.bundled()  # or Catalog([...]): your own sources only
tickets = Task(
    name="tickets",
    split="test",
    lead=TprAtFpr(fpr=0.01),
    metrics=[Auroc()],
    leaderboard=None,  # reported, and in no column of a leaderboard
)
# rows you already have: a frame or a parquet file per split
catalog.add(Local(name="tickets", splits={"test": Path("data/tickets.parquet")}, tasks=[tickets]))
short = Task(
    name="wasitai-short",  # your own task on a bundled source
    split="test",
    lead=TprAtFpr(fpr=0.01),
    metrics=[TprAtFpr(fpr=0.05), Auroc(), Flagged(), MacroF1()],
    leaderboard="fpr1",  # counts where the sets with a 1% cut do
    where=pl.col("text").str.len_chars() < 500,
)
catalog.add_task("wasitai", short)

detector = Checkpoint(Path("runs/v18"))  # a Detector, built with whatever it needs
runner = Runner(detector, catalog, results=Path("runs/v18/aidbench"))
readouts = runner.run(["wasitai", "wasitai-short", "tickets"])
results = Report(catalog).results(readouts)
```

`results` is a polars frame: `task`, `detector`, `variant`, `stale`, `leaderboard` (the task's
place), `scope`, `metric`, `n`, `value` and `error`, the standard error of the metrics that
estimate one.

- A detector is any instance: its constructor takes what it needs (a checkpoint, a config). One
  that isn't a module of its own overrides `name()`, which names its results folder.
- `results` is the readout cache of the CLI: the next run reuses what is current. Without it
  every run scores again and nothing is written.
- `Local` wants `sample_id`, `text` and `cls`; its other columns are kept for your tasks. A
  `Source` subclass takes constructor arguments too, when the rows need building.
- A task's `where` can read every column of the split, `text` included; the metrics get the rows
  it keeps, without their text. A new task on a split reuses the split's readouts.
- A task's `lead` is the metric the report shows it by, in a table with the other tasks of that
  lead; its `metrics` are in the results frame.
- A task's `leaderboard` is its place on a leaderboard, and every task states one: `fpr1`,
  `fpr5`, `human`, `ai`, `humanizer`, or `None` for a task that is in no column.
- A metric of yours subclasses `aidbench.Metric`; one that reads a detector's own column
  returns `aidbench.metric.NONE` for a detector without it.
- Progress goes to the `aidbench` logger at INFO; the CLI prints it, a library user configures
  logging.

`Report(catalog).tables(results)` are the tables of `aidb report`, and a formatter writes them:
`Terminal(Console())` prints to a terminal, `Markdown(file)` writes to an open text file. Your
checkpoints next to the published detectors, on the tasks you choose:

```python
from aidbench import Leaderboard, Readouts, Terminal
from rich.console import Console

tasks = ["wasitai", "wasitai-short"]
report = Report(catalog)
folder, sha = Readouts.fetch()  # aidbench/results, the latest commit
published = report.results(Readouts.scan(folder), tasks)
published.write_parquet("published.parquet")  # it changes with `sha` and `tasks` only

mine = report.results(readouts, tasks)
board = Leaderboard(pl.concat([published, mine]))
Terminal(Console()).write([board.table()])  # or Markdown(file)
board.frame.filter(detector="runs")  # polars, a row per variant: assert on it, log it, plot it
```

- A leaderboard reads nothing but results frames, and they add up: the published detectors are
  evaluated once and kept, a training run evaluates its own readouts only.
- A row is a detector variant, so the checkpoints of one detector rank next to each other.
- A column is over the tasks of the frame. A variant that lacks one of them has a null there:
  pass the same `tasks` to every `results` to rank on the sets all of them have.
- A task of yours joins the columns of its `leaderboard`, whatever else it reports: `fpr1` where
  the humans support a 1% cut, `fpr5` on a smaller set with humans, `human` or `ai` for the flag
  rate of the humans or of the AI rows alone, `humanizer` on a humanizer set. A place needs its
  metrics, and a task without them is refused: `TprAtFpr(fpr=0.05)`, `Auroc()`, `Flagged()` and
  `MacroF1()` for `fpr5`, `TprAtFpr(fpr=0.01)` too for `fpr1`, `Flagged()` for `human` and
  `ai`, `Bypass()` and `Flagged()` for `humanizer`. `Leaderboard(results, least=20)` lowers
  the rows a class needs for its own column.
- `board.sets` has the number of sets of each column. Any other view (one set across detectors,
  another mean) is a polars expression on the results frame.
- A format of your own is an `aidbench.Formatter` subclass: its `write(tables)` gets each
  `Table`, a polars `frame` with a `title`, a `footer` row and a `note`.

On several GPUs the same script runs under `accelerate launch --num_processes N`: every process
scores its share and gets all the readouts, and only the main one writes them.

## Publishing a source

The bundled sources load from the HF dataset `aidbench/data` at the commit their meta pins
(`snapshot=Snapshot(repo="aidbench/data", revision="<sha>")`), so users skip the build. After a
change to a source's `build`:

```
aidb build wasitai --out ../aidbench-data                        # writes wasitai/test.parquet
hf upload aidbench/data ../aidbench-data . --repo-type dataset   # needs write access
```

then pin the new commit in the source's snapshot. A build keeps what it downloads from GitHub,
Kaggle and Google Drive in the `datasets` cache (`~/.cache/huggingface/datasets/downloads`), as
the hub keeps its own: every upstream file is pinned, so it is downloaded once.

Plain `pytest` runs offline: it skips the tests that reach an upstream and the bundled detectors
with weights. `pytest -m network` checks that every pinned snapshot equals a fresh build, so a
forgotten upload or a wrong sha fails there; `pytest -m detectors` loads each bundled detector on
CPU and scores two rows. CI runs `ruff`, `ty check` and `pytest -m "not network and not
detectors"` on every PR and push to `main`. To release, tag a commit on `main` as `vX.Y.Z` and push the tag: the version is the
tag, and the release workflow runs the same checks, publishes the wheel and sdist to PyPI and
creates the GitHub release with generated notes.

## License

Apache-2.0. A detector submodule that copies upstream code carries the upstream license in its
own `LICENSE` file.
