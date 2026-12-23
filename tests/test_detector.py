import pytest

from aidbench.detector import Detector
from aidbench.errors import AidbError

VARIANTS = ["right", "human", "ai", "noverdict"]


def test_find_every_variant() -> None:
    found = Detector.find("fakes.oracle", None)
    assert [detector.meta().variant for detector in found] == VARIANTS


@pytest.mark.parametrize("variant", VARIANTS)
def test_find_one_variant(variant: str) -> None:
    [found] = Detector.find("fakes.oracle", variant)
    assert found.meta().variant == variant


@pytest.mark.parametrize(
    ("name", "variant"),
    [
        ("nope", None),  # not bundled
        ("fakes.nope", None),
        ("fakes.oracle", "nope"),
        ("fakes.twins", None),  # two classes of one variant
        ("fakes.toy", None),  # a module with no detector
    ],
)
def test_find_mistakes(name: str, variant: str | None) -> None:
    with pytest.raises(AidbError):
        Detector.find(name, variant)


def test_name_is_the_module() -> None:
    [outside] = Detector.find("fakes.oracle", "right")
    assert outside.name() == "fakes.oracle"
    bundled = Detector.bundled()[0]
    assert {detector.name() for detector in Detector.find(bundled, None)} == {bundled}
