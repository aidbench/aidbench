"""AI-generated text detection benchmark: eval sets, tasks, a runner and a report."""

from aidbench.catalog import Catalog
from aidbench.detector import Desc, Detector, Link, Metadata
from aidbench.errors import AidbError
from aidbench.format.formatter import Formatter
from aidbench.format.markdown import Markdown
from aidbench.format.terminal import Terminal
from aidbench.leaderboard import Leaderboard
from aidbench.local import Local
from aidbench.metric import Metric
from aidbench.report import Report
from aidbench.results import Readouts, Stamp
from aidbench.runner import Runner
from aidbench.schema import Schema
from aidbench.site import Site
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.table import Table
from aidbench.task import Task

__all__ = [
    "AidbError",
    "Catalog",
    "Desc",
    "Detector",
    "Formatter",
    "Leaderboard",
    "Link",
    "Local",
    "Markdown",
    "Metadata",
    "Metric",
    "Readouts",
    "Report",
    "Runner",
    "Schema",
    "Site",
    "Snapshot",
    "Source",
    "SourceMeta",
    "Stamp",
    "Table",
    "Task",
    "Terminal",
]
