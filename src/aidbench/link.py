"""A link from a detector or a source to its paper, report, post, code, demo or project site."""

from typing import Literal

from pydantic import BaseModel


class Link(BaseModel, frozen=True):
    kind: Literal["paper", "report", "blog", "code", "demo", "site"]
    url: str
    title: str = ""  # of a paper, its authors and venue: "Hu et al., NeurIPS 2023"
