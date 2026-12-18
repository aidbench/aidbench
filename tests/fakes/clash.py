"""A source with a task name `toy` already has."""

import polars as pl

from aidbench.metrics.flag_rate import FlagRate
from aidbench.source import SourceMeta
from aidbench.task import Task
from fakes.toy import Toy


class Clash(Toy):
    def meta(self) -> SourceMeta:
        return super().meta().model_copy(update={"name": "clash"})

    def tasks(self) -> list[Task]:
        return [Task(name="toy", split="test", group=pl.lit("all"), metrics=[FlagRate()])]
