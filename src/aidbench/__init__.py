"""AI-generated text detection benchmark: eval sets, tasks, a runner and a report."""

from aidbench.catalog import Catalog
from aidbench.detector import Detector, DetectorMeta
from aidbench.errors import AidbError
from aidbench.leaderboard import Leaderboard
from aidbench.local import Local
from aidbench.metric import Metric
from aidbench.report import Report
from aidbench.results import Readouts, Stamp
from aidbench.runner import Runner
from aidbench.schema import Schema
from aidbench.source import Snapshot, Source, SourceMeta
from aidbench.task import Task

__all__ = [
    "AidbError",
    "Catalog",
    "Detector",
    "DetectorMeta",
    "Leaderboard",
    "Local",
    "Metric",
    "Readouts",
    "Report",
    "Runner",
    "Schema",
    "Snapshot",
    "Source",
    "SourceMeta",
    "Stamp",
    "Task",
]
