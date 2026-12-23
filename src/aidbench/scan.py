"""The classes of a module by its name: how the CLI finds sources and detectors."""

import importlib
import inspect
import pkgutil
from types import ModuleType


class Scan:
    @staticmethod
    def names(package: ModuleType) -> list[str]:
        """The modules of a package, by their short names."""
        return [module.name for module in pkgutil.iter_modules(package.__path__)]

    @staticmethod
    def instances[T](module: str, base: type[T]) -> list[T] | None:
        """An instance of each concrete `base` class a module defines; None for no such module."""
        try:
            found = importlib.import_module(module)
        except ModuleNotFoundError as e:
            if e.name is None or not f"{module}.".startswith(f"{e.name}."):
                raise  # a dependency of the module is missing, not the module
            return None
        return [
            cls()
            for cls in vars(found).values()
            if inspect.isclass(cls)
            and issubclass(cls, base)
            and cls.__module__ == found.__name__
            and not inspect.isabstract(cls)
        ]
