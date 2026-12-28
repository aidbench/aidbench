"""aidb: list, build, run, report, leaderboard and site."""

import json
import logging
import sys
from pathlib import Path
from typing import Annotated, Literal

import datasets
import huggingface_hub
import polars as pl
import transformers
import typer
from accelerate import PartialState
from accelerate.utils import parse_flag_from_env
from rich import box
from rich.console import Console
from rich.table import Column, Table

from aidbench.catalog import Catalog
from aidbench.detector import Desc, Detector
from aidbench.errors import AidbError
from aidbench.format.formatter import Formatter
from aidbench.format.markdown import Markdown
from aidbench.format.terminal import Terminal
from aidbench.leaderboard import Leaderboard
from aidbench.report import Report
from aidbench.results import RESULTS_REPO, Readouts
from aidbench.runner import Runner
from aidbench.schema import Schema
from aidbench.site import Site

RESULTS = Path("results")  # a local cache of runs; the official results are in RESULTS_REPO
SITE = Path("site/src/data")  # where the Astro project in site/ reads its data
DATA_REPO = "aidbench/data"  # where the bundled sources publish their snapshots
app = typer.Typer(
    no_args_is_help=True,
    help="AI-generated text detection benchmark.",
    add_completion=False,
    rich_markup_mode=None,
    pretty_exceptions_show_locals=False,
)

Sources = Annotated[
    list[str] | None,
    typer.Option("--sources", metavar="MODULE", help="a module with your own sources"),
]
Format = Annotated[
    Literal["ascii", "markdown"],
    typer.Option("--format", metavar="FORMAT", help="ascii for a terminal, markdown for a PR"),
]
Folder = Annotated[
    Path | None,
    typer.Argument(metavar="[DIR]", help=f"a results folder; {RESULTS_REPO} when left out"),
]
Revision = Annotated[
    str | None,
    typer.Option(metavar="SHA", help=f"the commit of {RESULTS_REPO}; the latest when left out"),
]


def main() -> None:
    try:
        app()
    except AidbError as e:
        if PartialState().is_main_process:  # every rank raises it alike
            Console(stderr=True, highlight=False).print(f"error: {e}", style="red", markup=False)
        raise SystemExit(1) from None


@app.callback()
def progress() -> None:
    """Progress lines of the library on stderr, its own logger only, the main process's only."""
    handler = logging.StreamHandler()  # the stderr of this call, so a new one per call
    handler.setFormatter(logging.Formatter("%(message)s"))
    log = logging.getLogger("aidbench")
    log.handlers = [handler]
    log.setLevel(logging.INFO)
    # the first PartialState sets it for all; `accelerate launch --cpu` sets the flag
    if not PartialState(cpu=parse_flag_from_env("ACCELERATE_USE_CPU")).is_main_process:
        log.setLevel(logging.WARNING)
        huggingface_hub.utils.disable_progress_bars()
        datasets.disable_progress_bars()
        transformers.logging.set_verbosity_error()


def catalog_of(modules: list[str] | None) -> Catalog:
    """The bundled sources and those of the `--sources` modules."""
    catalog = Catalog.bundled()
    for module in modules or []:
        for source in Catalog.scan(module):
            catalog.add(source)
    return catalog


def evaluated(
    reporter: Report, readouts: list[Readouts]
) -> tuple[pl.DataFrame, dict[tuple[str, str], Desc]]:
    """The results of readouts, each detector's checked against the code when the code has it,
    and the descriptions of the variants it has, by detector and variant."""
    by: dict[str, list[Readouts]] = {}
    for found in readouts:
        by.setdefault(found.stamp.detector, []).append(found)
    parts, descs = [], {}
    for name, own in by.items():
        try:
            coded = Detector.find(name, None)
        except AidbError:
            coded = None  # not in the code: every readout counts, none is checked for its version
        parts.append(reporter.results(own, None, coded))
        descs |= {(name, desc.variant): desc for desc in [d.desc() for d in coded or []]}
    results = pl.concat(parts)
    if results.is_empty():
        raise AidbError("no results for any known task (a task outside aidbench needs --sources)")
    return results, descs


def fetched(folder: Path | None, revision: str | None) -> tuple[list[Readouts], str]:
    """The readouts of a results folder, or of `RESULTS_REPO` at a revision when none is given,
    and where they are from: `<repo>@<sha>`, empty for a folder."""
    if folder and revision:
        raise AidbError(f"--revision is a commit of {RESULTS_REPO}, not of a local folder")
    origin = ""
    if folder is None:
        folder, sha = Readouts.fetch(revision)
        origin = f"{RESULTS_REPO}@{sha[:7]}"
    readouts = Readouts.scan(folder)
    if not readouts:
        raise AidbError(f"{folder} has no readouts")
    return readouts, origin


def formatter(format: str) -> Formatter:
    """The formatter of a `--format`, on the standard output."""
    match format:
        case "markdown":
            return Markdown(sys.stdout)
        case _:
            return Terminal(Console(highlight=False))


def listing(*headers: str) -> Table:
    """A table that folds long cells, URLs included, instead of cutting them."""
    return Table(*[Column(h, overflow="fold") for h in headers], box=box.SIMPLE_HEAD)


@app.command("list")
def list_(
    sources: Sources = None,
    detector: Annotated[
        str | None,
        typer.Option(metavar="MODULE", help="a detector module outside aidbench"),
    ] = None,
) -> None:
    """List sources, tasks and detectors."""
    console = Console(highlight=False)
    catalog = catalog_of(sources)
    table = listing("source", "splits", "data", "license", "description")
    for name, source in catalog.sources.items():
        meta = source.meta()
        snapshot = meta.snapshot
        data = (
            f"{snapshot.repo}@{snapshot.revision[:7]}"
            if snapshot
            else f"built from {', '.join(meta.upstream)}"
        )
        table.add_row(name, ", ".join(meta.splits), data, meta.license, meta.description)
    console.print(table)
    table = listing("task", "split", "leaderboard", "metrics")
    for name, (source, task) in catalog.tasks.items():
        metrics = ", ".join(m.name() for m in task.reported())
        split = f"{source.meta().name}/{task.split}"
        table.add_row(name, split, task.leaderboard or "", metrics)
    console.print(table)
    table = listing("detector", "variant", "version", "name", "size", "license")
    for module in Detector.bundled() + ([detector] if detector else []):
        for found in Detector.find(module, None):
            desc = found.desc()
            version, size = str(desc.version), desc.size or ""
            table.add_row(module, desc.variant, version, desc.name, size, desc.license)
    console.print(table)


@app.command()
def build(
    source: Annotated[str, typer.Argument(metavar="SOURCE", help="a source name")],
    sources: Sources = None,
    out: Annotated[
        Path | None,
        typer.Option(metavar="DIR", help="write DIR/<source>/<split>.parquet, to publish"),
    ] = None,
) -> None:
    """Build a source from upstream.

    Builds every split, even of a source with a snapshot, and shows its rows per class."""
    console = Console(highlight=False)
    found = catalog_of(sources).source(source)
    classes = Schema.CLASS.categories.to_list()
    table = listing("split", "rows", *classes, *(["file"] if out else []))
    for column in table.columns[1 : 2 + len(classes)]:
        column.justify = "right"
    for split in found.meta().splits:
        rows = found.built(split)
        counts = dict(rows["cls"].value_counts().iter_rows())
        cells = [f"{len(rows):,}", *[f"{counts.get(c, 0):,}" for c in classes]]
        if out is not None:
            path = out / source / f"{split}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            rows.write_parquet(path)
            cells.append(str(path))
        table.add_row(split, *cells)
    console.print(table)
    if out is not None:
        upload = f"hf upload {DATA_REPO} {out} . --repo-type dataset"
        console.print(f"to publish: {upload}, then pin its commit in the snapshot", soft_wrap=True)


@app.command()
def run(
    detector: Annotated[
        str,
        typer.Option(metavar="MODULE", help="a module in aidbench.detectors, or a dotted path"),
    ],
    task: Annotated[
        list[str], typer.Option("--task", "-t", metavar="TASK", help="a task to score")
    ],
    variant: Annotated[
        str | None,
        typer.Option("--variant", metavar="VARIANT", help="one variant; all when left out"),
    ] = None,
    sources: Sources = None,
    results: Annotated[
        Path,
        typer.Option(metavar="DIR", help="reads and writes DIR/<detector>/<variant>"),
    ] = RESULTS,
    rescore: Annotated[
        bool, typer.Option("--rescore", help="score even the splits that are current")
    ] = False,
    workers: Annotated[
        int,
        typer.Option(metavar="N", help="processes per GPU that prepare batches ahead; 0 for none"),
    ] = 8,
) -> None:
    """Score tasks with a detector.

    Scores the splits of the tasks with each variant of the detector, reusing the current
    readouts in the results folder, then shows the results."""
    console = Console(highlight=False)
    catalog = catalog_of(sources)
    state = PartialState()
    readouts = []
    detectors = Detector.find(detector, variant)
    try:
        for found in detectors:
            readouts += Runner(found, catalog, results, rescore, state, workers).run(task)
    finally:
        state.destroy_process_group()
    if not state.is_main_process:
        return
    console.print()
    reporter = Report(catalog)
    Terminal(console).write(reporter.tables(reporter.results(readouts, task, detectors)))
    name = detectors[0].name()
    console.print(f"all results: aidb report {results / name}", soft_wrap=True)
    if name in Detector.bundled():
        upload = f"hf upload {RESULTS_REPO} {results / name} {name} --repo-type dataset"
        console.print(f"to publish: {upload}", soft_wrap=True)


@app.command()
def report(
    folder: Annotated[
        Path,
        typer.Argument(
            metavar="DIR",
            help="a detector's folder of readouts, results/<detector>, or one variant's in it",
        ),
    ],
    sources: Sources = None,
    format: Format = "ascii",
    out: Annotated[
        Path | None, typer.Option(metavar="DIR", help="also write DIR/report.json")
    ] = None,
) -> None:
    """Show a detector's results.

    For each of its variants, tables with a row per eval set: one per lead metric, then the
    flag rates of its own verdict."""
    reporter = Report(catalog_of(sources))
    readouts = Readouts.scan(folder)
    names = sorted({found.stamp.detector for found in readouts})
    if len(names) != 1:
        found = f"the readouts of {len(names)} detectors" if names else "no readouts"
        hint = "a report is of one, results/<detector>; aidb leaderboard ranks them"
        raise AidbError(f"{folder} has {found}; {hint}")
    results, _ = evaluated(reporter, readouts)
    formatter(format).write(reporter.tables(results))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(results.to_dicts(), indent=1) + "\n")


@app.command()
def leaderboard(
    folder: Folder = None,
    revision: Revision = None,
    sources: Sources = None,
    format: Format = "ascii",
    out: Annotated[
        Path | None, typer.Option(metavar="DIR", help="also write DIR/leaderboard.json")
    ] = None,
) -> None:
    """Rank the detectors of a results folder.

    A row per detector variant, sorted by its tpr@1%fpr. A column is the mean over the eval sets
    whose task is placed in it, and a dash for a variant that lacks one of them."""
    readouts, origin = fetched(folder, revision)
    board = Leaderboard(*evaluated(Report(catalog_of(sources)), readouts))
    formatter(format).write([board.table()])
    if origin:
        typer.echo(f"results: {origin}")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "leaderboard.json").write_text(json.dumps(board.frame.to_dicts(), indent=1) + "\n")


@app.command()
def site(
    folder: Folder = None,
    revision: Revision = None,
    sources: Sources = None,
    out: Annotated[Path, typer.Option(metavar="DIR", help="writes DIR/site.json")] = SITE,
) -> None:
    """Write the data of the website.

    The leaderboard and each variant's report in one JSON file: the Astro project in site/
    builds its pages from it."""
    readouts, origin = fetched(folder, revision)
    reporter = Report(catalog_of(sources))
    path = Site.of(reporter, *evaluated(reporter, readouts), origin).save(out)
    typer.echo(f"wrote {path}; the pages: npm --prefix site run build")
