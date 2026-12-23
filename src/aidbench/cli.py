"""aidb: list, build, run and report."""

import json
import logging
from pathlib import Path
from typing import Annotated, Literal

import datasets
import huggingface_hub
import transformers
import typer
from accelerate import PartialState
from accelerate.utils import parse_flag_from_env
from rich import box
from rich.console import Console
from rich.table import Column, Table

from aidbench.catalog import Catalog
from aidbench.detector import Detector
from aidbench.errors import AidbError
from aidbench.report import Report
from aidbench.results import RESULTS_REPO, Readouts
from aidbench.runner import Runner
from aidbench.schema import Schema

RESULTS = Path("results")  # a local cache of runs; the official results are in RESULTS_REPO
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


def coded(readouts: list[Readouts]) -> list[Detector]:
    """The detectors the readouts name that the code has."""
    found = []
    for name in dict.fromkeys(r.stamp.detector for r in readouts):
        try:
            found += Detector.find(name, None)
        except AidbError:
            pass  # not in the code: the report skips its readouts
    return found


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
            else f"built from {meta.upstream}"
        )
        table.add_row(name, ", ".join(meta.splits), data, meta.license, meta.description)
    console.print(table)
    table = listing("task", "split", "metrics")
    for name, (source, task) in catalog.tasks.items():
        metrics = ", ".join(m.name() for m in task.reported())
        table.add_row(name, f"{source.meta().name}/{task.split}", metrics)
    console.print(table)
    table = listing("detector", "variant", "version", "license", "reference")
    for module in Detector.bundled() + ([detector] if detector else []):
        for found in Detector.find(module, None):
            meta = found.meta()
            table.add_row(module, meta.variant, str(meta.version), meta.license, meta.reference)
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
            readouts += Runner(found, catalog, results, rescore, state).run(task)
    finally:
        state.destroy_process_group()
    if not state.is_main_process:
        return
    console.print()
    reporter = Report(catalog)
    reporter.show(reporter.results(readouts, task, detectors), console)
    console.print(f"all results: aidb report {results}", soft_wrap=True)
    name = detectors[0].name()
    if name in Detector.bundled():
        upload = f"hf upload {RESULTS_REPO} {results / name} {name} --repo-type dataset"
        console.print(f"to publish: {upload}", soft_wrap=True)


@app.command()
def report(
    folders: Annotated[
        list[Path] | None,
        typer.Argument(
            metavar="[DIR]...",
            help=f"a local results folder, or a detector or variant folder in it; {RESULTS_REPO} "
            "when left out",
        ),
    ] = None,
    revision: Annotated[
        str | None,
        typer.Option(metavar="SHA", help=f"the commit of {RESULTS_REPO}; the latest when left out"),
    ] = None,
    sources: Sources = None,
    format: Annotated[
        Literal["ascii", "markdown"],
        typer.Option("--format", metavar="FORMAT", help="ascii for a terminal, markdown for a PR"),
    ] = "ascii",
    out: Annotated[
        Path | None, typer.Option(metavar="DIR", help="also write DIR/report.json")
    ] = None,
) -> None:
    """Show results, a table per task."""
    reporter = Report(catalog_of(sources))
    if folders and revision:
        raise AidbError(f"--revision is a commit of {RESULTS_REPO}, not of local folders")
    origin = None
    if not folders:
        folder, sha = Readouts.fetch(revision)
        folders, origin = [folder], f"results: {RESULTS_REPO}@{sha[:7]}"
    readouts = [found for folder in folders for found in Readouts.scan(folder)]
    results = reporter.results(readouts, None, coded(readouts))
    if results.is_empty():
        raise AidbError("no results for any known task (a task outside aidbench needs --sources)")
    if format == "markdown":
        typer.echo(reporter.markdown(results))
    else:
        reporter.show(results, Console(highlight=False))
    if origin is not None:
        typer.echo(f"\n{origin}")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(results.to_dicts(), indent=1) + "\n")
