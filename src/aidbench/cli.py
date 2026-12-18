"""aidb: list, build, run and report."""

import json
import logging
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich import box
from rich.console import Console
from rich.table import Column, Table

from aidbench.catalog import Catalog
from aidbench.detector import Detector
from aidbench.errors import AidbError
from aidbench.report import Report
from aidbench.runner import Runner
from aidbench.submission import Submission

app = typer.Typer(
    no_args_is_help=True,
    help="AI-generated text detection benchmark.",
    pretty_exceptions_show_locals=False,
)

Sources = Annotated[
    list[str] | None, typer.Option("--sources", help="modules with your own sources")
]


def main() -> None:
    try:
        app()
    except AidbError as e:
        Console(stderr=True, highlight=False).print(f"error: {e}", style="red", markup=False)
        raise SystemExit(1) from None


@app.callback()
def progress() -> None:
    """Progress lines of the library on stderr, its own logger only."""
    log = logging.getLogger("aidbench")
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)


def listing(*headers: str) -> Table:
    """A table for `aidb list` that folds long cells, URLs included, instead of cutting them."""
    return Table(*[Column(h, overflow="fold") for h in headers], box=box.SIMPLE_HEAD)


@app.command("list")
def list_(
    sources: Sources = None,
    detector: Annotated[str | None, typer.Option(help="a detector module outside aidbench")] = None,
) -> None:
    """Sources, tasks, and detectors with their versions."""
    console = Console(highlight=False)
    catalog = Catalog(sources or [])
    table = listing("source", "splits", "data", "license", "description")
    for name, source in catalog.sources.items():
        meta = source.meta()
        data = "aidbench/data" if meta.cached else f"built from {meta.upstream}"
        table.add_row(name, ", ".join(meta.splits), data, meta.license, meta.description)
    console.print(table)
    table = listing("task", "split", "groups", "metrics")
    for name, (source, task) in catalog.tasks.items():
        metrics = ", ".join(m.name() for m in task.metrics)
        table.add_row(name, f"{source.meta().name}/{task.split}", str(task.group), metrics)
    console.print(table)
    table = listing("detector", "version", "license", "reference")
    for module in Detector.bundled() + ([detector] if detector else []):
        for found in Detector.find(module, None):
            meta = found.meta()
            table.add_row(module, meta.version, meta.license, meta.reference)
    console.print(table)


@app.command()
def build(source: str, sources: Sources = None) -> None:
    """Builds a source from its upstream into the datasets cache."""
    found = Catalog(sources or []).source(source)
    for split in found.meta().splits:
        rows = found.build(split)
        typer.echo(f"{source}/{split}: {len(rows):,} rows")


@app.command()
def run(
    detector: Annotated[str, typer.Option(help="a module in aidbench.detectors, or a dotted path")],
    task: Annotated[list[str], typer.Option("--task", "-t", help="a task to score")],
    version: Annotated[str | None, typer.Option(help="one version; all when left out")] = None,
    sources: Sources = None,
    revision: Annotated[str, typer.Option(help="the aidbench/data revision")] = "main",
    device: Annotated[str, typer.Option()] = "cuda",
    out: Annotated[Path, typer.Option(help="writes <out>/<detector>-<version>")] = Path("runs"),
) -> None:
    """Scores the splits of the tasks with each version of a detector, then shows the results."""
    console = Console(highlight=False)
    catalog = Catalog(sources or [])
    submissions, folders = [], []
    for found in Detector.find(detector, version):
        submission = Runner(found, catalog, revision, device).run(task)
        folders.append(str(submission.save(out)))
        submissions.append(submission)
        console.print(f"wrote {folders[-1]}", soft_wrap=True)
    console.print()
    reporter = Report(catalog)
    reporter.show(reporter.results(submissions), console)
    hint = f"compare with others: aidb report {' '.join(folders)} <other folders>"
    console.print(hint, soft_wrap=True)


@app.command()
def report(
    folders: Annotated[list[Path], typer.Argument(help="submission folders")],
    sources: Sources = None,
    format: Annotated[
        Literal["ascii", "markdown"], typer.Option(help="ascii for a terminal, markdown for a PR")
    ] = "ascii",
    out: Annotated[Path | None, typer.Option(help="also write report.json here")] = None,
) -> None:
    """The results of submissions, a table per task."""
    reporter = Report(Catalog(sources or []))
    results = reporter.results([Submission.load(folder) for folder in folders])
    if format == "markdown":
        typer.echo(reporter.markdown(results))
    else:
        reporter.show(results, Console(highlight=False))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(results.to_dicts(), indent=1) + "\n")
