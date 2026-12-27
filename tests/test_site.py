"""The website's data, on the fakes."""

import polars as pl

from aidbench.catalog import Catalog
from aidbench.report import Report
from aidbench.results import Readouts
from aidbench.site import Site


def test_pages_follow_the_leaderboard(
    catalog: Catalog, readouts: list[Readouts], results: pl.DataFrame
) -> None:
    """The site links row i of the leaderboard to page i, and titles a page by its variant."""
    site = Site.of(Report(catalog), results, readouts)
    labels = [f"{page.detector} {page.variant}" for page in site.variants]
    assert labels == [row[0] for row in site.leaderboard.rows]
    titles = [sheet.title for page in site.variants for sheet in page.tables]
    assert titles and not any("fakes.oracle" in title for title in titles)
