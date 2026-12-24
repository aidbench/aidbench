import polars as pl
import pytest

from aidbench.metrics.tpr_at_fpr import TprAtFpr


@pytest.mark.parametrize(
    ("variant", "task", "scope", "metric", "expected"),
    [
        ("right", "toy", "all", "auroc", 1.0),
        ("ai", "toy", "all", "auroc", 0.5),
        ("human", "toy", "all", "auroc", 0.5),
        ("right", "toy-extra", "all", "auroc", 1.0),
        ("right", "toy", "all", "tpr@1%fpr", 1.0),
        ("right", "toy", "generated", "tpr@1%fpr", 1.0),
        ("right", "toy", "edited", "tpr@1%fpr", 1.0),
        ("right", "toy", "human", "tpr@1%fpr", None),
        ("ai", "toy", "generated", "tpr@1%fpr", 0.0),
        ("human", "toy", "generated", "tpr@1%fpr", 0.0),
        ("right", "toy", "human", "flagged", 0.0),
        ("right", "toy", "generated", "flagged", 1.0),
        ("ai", "toy", "human", "flagged", 1.0),
        ("noverdict", "toy", "human", "flagged", None),
        ("noverdict", "toy", "generated", "tpr@1%fpr", 1.0),
        ("right", "toy", "all", "f1", 1.0),
        ("ai", "toy", "all", "f1", None),  # a binary detector
        ("human", "toy", "all", "f1", None),
        ("noverdict", "toy", "all", "f1", None),
        ("right", "toy-edits", "all", "spearman_amount", 1.0),
        ("noverdict", "toy-edits", "all", "spearman_amount", None),
        ("right", "toy-edits", "all", "1-gap", 1.0),
        ("human", "toy-edits", "all", "1-gap", 0.75),
        ("ai", "toy-edits", "all", "1-gap", 0.25),
        ("noverdict", "toy-edits", "all", "1-gap", None),
        ("right", "toy-ai", "generated", "flagged", 1.0),
        ("human", "toy-ai", "generated", "flagged", 0.0),
        ("noverdict", "toy-ai", "generated", "flagged", None),
        ("right", "toy-ai", "all", "bypass", 0.0),
        ("human", "toy-ai", "all", "bypass", 1.0),
        ("noverdict", "toy-ai", "all", "bypass", None),
    ],
)
def test_value(
    results: pl.DataFrame,
    variant: str,
    task: str,
    scope: str,
    metric: str,
    expected: float | None,
) -> None:
    """The oracles' values on the toy tasks; None: the metric has no value there."""
    cells = results.filter(variant=variant, task=task, scope=scope, metric=metric)
    assert cells["value"].to_list() == ([] if expected is None else [pytest.approx(expected)])


def error(humans: int) -> float:
    """The error of tpr@1%fpr over all AI rows: humans spread evenly over 0..1, AI over 0.5..1.5."""
    scores = [i / humans for i in range(humans)] + [0.5 + i / 1000 for i in range(1000)]
    rows = pl.DataFrame({"cls": ["human"] * humans + ["generated"] * 1000, "score": scores})
    [found] = TprAtFpr(fpr=0.01).compute(rows).filter(scope="all")["error"]
    return found


def test_error_shrinks_with_more_humans() -> None:
    assert error(200) > error(20_000) > 0


def test_no_error_far_from_the_cut(results: pl.DataFrame) -> None:
    """Every AI row of the toy is above every human: the cut can move and the value can't."""
    cells = results.filter(variant="right", task="toy", metric="tpr@1%fpr")
    assert cells["error"].to_list() == [0.0, 0.0, 0.0]
