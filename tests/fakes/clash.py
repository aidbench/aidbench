"""A source with a task name `toy` already has."""

from aidbench.metrics.auroc import Auroc
from aidbench.source import SourceMeta
from aidbench.task import Task
from fakes.toy import Toy


class Clash(Toy):
    def meta(self) -> SourceMeta:
        return super().meta().model_copy(update={"name": "clash"})

    def tasks(self) -> list[Task]:
        return [Task(name="toy", split="test", lead=Auroc(), metrics=[], leaderboard=None)]
