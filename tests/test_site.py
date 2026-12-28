"""The website's data, on the fakes."""

import polars as pl

from aidbench.catalog import Catalog
from aidbench.detector import Detector
from aidbench.report import Report
from aidbench.site import Site


def test_pages_follow_the_leaderboard(catalog: Catalog, results: pl.DataFrame) -> None:
    """The site links row i of the leaderboard to page i, and titles a page by its variant."""
    descs = {
        ("fakes.oracle", d.desc().variant): d.desc() for d in Detector.find("fakes.oracle", None)
    }
    site = Site.of(Report(catalog), results, descs)
    assert [page.name for page in site.variants] == [row[0] for row in site.leaderboard.rows]
    titles = [sheet.title for page in site.variants for sheet in page.tables]
    assert titles and not any("fakes.oracle" in title for title in titles)
