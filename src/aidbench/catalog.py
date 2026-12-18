"""Every source and task: the modules of `aidbench.sources` and the user's own, scanned."""

import importlib
import inspect
import pkgutil

import aidbench.sources
from aidbench.errors import AidbError
from aidbench.source import Source
from aidbench.task import Task


class Catalog:
    def __init__(self, modules: list[str]) -> None:
        bundled = [m.name for m in pkgutil.iter_modules(aidbench.sources.__path__)]
        self.sources: dict[str, Source] = {}
        self.tasks: dict[str, tuple[Source, Task]] = {}
        for name in dict.fromkeys([f"aidbench.sources.{m}" for m in bundled] + modules):
            for source in Catalog.scan(name):
                self.add(source)

    @staticmethod
    def scan(module: str) -> list[Source]:
        """The non-abstract `Source` classes defined in `module`, instantiated."""
        try:
            found = importlib.import_module(module)
        except ModuleNotFoundError as e:
            if e.name is None or not f"{module}.".startswith(f"{e.name}."):
                raise  # a dependency of the module is missing, not the module
            raise AidbError(f"no module {module!r} for --sources") from e
        return [
            cls()
            for cls in vars(found).values()
            if inspect.isclass(cls)
            and issubclass(cls, Source)
            and cls.__module__ == found.__name__
            and not inspect.isabstract(cls)
        ]

    def add(self, source: Source) -> None:
        name = source.meta().name
        if name in self.sources:
            raise AidbError(f"two sources named {name!r}")
        self.sources[name] = source
        for task in source.tasks():
            if task.name in self.tasks:
                raise AidbError(f"two tasks named {task.name!r}")
            self.tasks[task.name] = (source, task)

    def source(self, name: str) -> Source:
        if name not in self.sources:
            known = ", ".join(self.sources)
            raise AidbError(f"no source {name!r}; sources: {known} (others need --sources)")
        return self.sources[name]

    def task(self, name: str) -> tuple[Source, Task]:
        if name not in self.tasks:
            known = ", ".join(self.tasks)
            raise AidbError(f"no task {name!r}; tasks: {known} (others need --sources)")
        return self.tasks[name]
