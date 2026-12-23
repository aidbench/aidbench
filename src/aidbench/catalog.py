"""Sources and the tasks on them, by name."""

from collections.abc import Sequence

import aidbench.sources
from aidbench.errors import AidbError
from aidbench.scan import Scan
from aidbench.source import Source
from aidbench.task import Task


class Catalog:
    def __init__(self, sources: Sequence[Source] = ()) -> None:
        self.sources: dict[str, Source] = {}
        self.tasks: dict[str, tuple[Source, Task]] = {}
        for source in sources:
            self.add(source)

    @staticmethod
    def bundled() -> Catalog:
        """Every source of `aidbench.sources`."""
        modules = [f"{aidbench.sources.__name__}.{name}" for name in Scan.names(aidbench.sources)]
        return Catalog([source for module in modules for source in Catalog.scan(module)])

    @staticmethod
    def scan(module: str) -> list[Source]:
        """The sources a module defines."""
        found = Scan.instances(module, Source)
        if found is None:
            raise AidbError(f"no module {module!r}")
        return found

    def add(self, source: Source) -> None:
        """A source and its tasks."""
        name = source.meta().name
        if name in self.sources:
            raise AidbError(f"two sources named {name!r}")
        self.sources[name] = source
        for task in source.tasks():
            self.add_task(name, task)

    def add_task(self, source: str, task: Task) -> None:
        """A task on a split of a source of the catalog."""
        found = self.source(source)
        found.check(task.split)
        if task.name in self.tasks:
            raise AidbError(f"two tasks named {task.name!r}")
        self.tasks[task.name] = (found, task)

    def source(self, name: str) -> Source:
        if name not in self.sources:
            raise AidbError(f"no source {name!r}; sources: {', '.join(self.sources)}")
        return self.sources[name]

    def task(self, name: str) -> tuple[Source, Task]:
        if name not in self.tasks:
            raise AidbError(f"no task {name!r}; tasks: {', '.join(self.tasks)}")
        return self.tasks[name]
