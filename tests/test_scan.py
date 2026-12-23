import fakes
import pytest
from fakes.clash import Clash
from fakes.oracle import Right

from aidbench.detector import Detector
from aidbench.scan import Scan
from aidbench.source import Source


def test_instances_of_the_module_own_classes() -> None:
    """`fakes.clash` imports `Toy`; only its own `Clash` is found."""
    found = Scan.instances("fakes.clash", Source)
    assert found is not None and [type(source) for source in found] == [Clash]


def test_instances_of_the_base_only() -> None:
    assert Scan.instances("fakes.clash", Detector) == []
    found = Scan.instances("fakes.oracle", Detector)
    assert found is not None and Right in [type(detector) for detector in found]


@pytest.mark.parametrize("module", ["fakes.missing", "missing", "fakes.toy.missing"])
def test_no_such_module(module: str) -> None:
    assert Scan.instances(module, Source) is None


def test_missing_dependency_raises() -> None:
    """A module that is there and imports one that isn't: the import error, not None."""
    with pytest.raises(ModuleNotFoundError):
        Scan.instances("fakes.broken", Source)


def test_names() -> None:
    assert {"toy", "oracle", "clash"} <= set(Scan.names(fakes))
