"""aidb: list, build, run and report."""

import json
from pathlib import Path
from typing import Annotated

import typer

from aidbench.catalog import Catalog
from aidbench.detector import Detector
from aidbench.report import Report
from aidbench.runner import Runner
from aidbench.submission import Submission

app = typer.Typer(no_args_is_help=True, help="AI-generated text detection benchmark.")

Sources = Annotated[
    list[str] | None, typer.Option("--sources", help="modules with your own sources")
]


@app.command("list")
def list_(
    sources: Sources = None,
    detector: Annotated[str | None, typer.Option(help="a detector module outside aidbench")] = None,
) -> None:
    """Sources, tasks, and detectors with their versions."""
    catalog = Catalog(sources or [])
    for name, source in catalog.sources.items():
        meta = source.meta()
        typer.echo(f"source {name}: splits {meta.splits}, cached {meta.cached}")
    for name, (source, task) in catalog.tasks.items():
        typer.echo(f"task {name}: {source.meta().name}/{task.split}")
    for module in Detector.bundled() + ([detector] if detector else []):
        versions = [d.meta().version for d in Detector.find(module, None)]
        typer.echo(f"detector {module}: versions {versions}")


@app.command()
def build(source: str, sources: Sources = None) -> None:
    """Builds a source from its upstream into the datasets cache."""
    found = Catalog(sources or []).source(source)
    for split in found.meta().splits:
        rows = found.build(split)
        typer.echo(f"{source}/{split}: {len(rows)} rows")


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
    """Scores the splits of the tasks with each version of a detector."""
    catalog = Catalog(sources or [])
    for found in Detector.find(detector, version):
        folder = Runner(found, catalog, revision, device).run(task).save(out)
        typer.echo(f"wrote {folder}")


@app.command()
def report(
    folders: Annotated[list[Path], typer.Argument(help="submission folders")],
    sources: Sources = None,
    out: Annotated[Path | None, typer.Option(help="also write report.json here")] = None,
) -> None:
    """The results of submissions, a table per task."""
    reporter = Report(Catalog(sources or []))
    results = reporter.results([Submission.load(folder) for folder in folders])
    typer.echo(Report.markdown(results))
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(results.to_dicts(), indent=1) + "\n")
