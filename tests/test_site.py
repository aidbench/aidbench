"""The website's data, on the fakes."""

import polars as pl

from aidbench.catalog import Catalog
from aidbench.detector import Detector
from aidbench.report import Report
from aidbench.site import Site


def test_rows_link_to_pages(catalog: Catalog, results: pl.DataFrame) -> None:
    """Every row of a board is keyed by a variant the site has, every row of a variant's table
    by an eval set of a dataset."""
    descs = {
        ("fakes.oracle", d.desc().variant): d.desc() for d in Detector.find("fakes.oracle", None)
    }
    site = Site.of(Report(catalog), results, descs)
    variants = {f"{page.detector}/{page.variant}" for page in site.variants}
    sets = {
        f"{dataset.meta.name}/{found.name}": found
        for dataset in site.datasets
        for found in dataset.sets
    }
    boards = [site.leaderboard, *[found.board for found in sets.values()]]
    assert all(len(board.keys) == len(board.rows) for board in boards)
    assert all(variants.issuperset(board.keys) for board in boards)
    tables = [sheet for page in site.variants for sheet in page.tables]
    assert tables and all(len(sheet.keys) == len(sheet.rows) for sheet in tables)
    assert all(sets.keys() >= set(sheet.keys) for sheet in tables)


def test_share_has_a_place_more_than_a_score(catalog: Catalog, results: pl.DataFrame) -> None:
    """The site tells a share from a score by its places: four, to show a percentage to two,
    where a score has the three `aidb` prints."""
    board = Site.of(Report(catalog), results, {}).leaderboard
    cells = dict(zip(board.columns, board.rows[0], strict=True))
    assert [len(cells[name]) for name in ["tpr@1%fpr", "± tpr@5%fpr", "auroc"]] == [6, 6, 5]
