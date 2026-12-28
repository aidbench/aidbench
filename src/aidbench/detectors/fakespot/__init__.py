"""Fakespot (Mozilla): RoBERTa-base, the open part of APOLLO, P(AI). The text goes through the
`clean_text` of the `utils.py` in its model repo: markdown stripped, line breaks and repeated
spaces collapsed."""

import re
from datetime import date
from html import unescape

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link

MARKDOWN = [  # `clean_markdown`, in its order
    (r"```.*?```", "", re.DOTALL),  # code blocks
    (r"`[^`]*`", "", 0),  # inline code
    (r"!\[.*?\]\(.*?\)", "", 0),  # images
    (r"\[([^\]]+)\]\(.*?\)", r"\1", 0),  # links keep their text
    (r"(\*\*|__)(.*?)\1", r"\2", 0),  # bold
    (r"(\*|_)(.*?)\1", r"\2", 0),  # italic
    (r"#+ ", "", 0),  # headings
    (r"^>.*$", "", re.MULTILINE),  # blockquotes
    (r"^(\s*[-*+]|\d+\.)\s+", "", re.MULTILINE),  # list markers
    (r"^\s*[-*_]{3,}\s*$", "", re.MULTILINE),  # horizontal rules
    (r"\|.*?\|", "", 0),  # tables
    (r"<.*?>", "", 0),  # html tags
]


class Fakespot(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="roberta-base-v1",
            version=1,
            name="Fakespot",
            size="125M",
            repo="fakespot-ai/roberta-base-ai-text-detection-v1",
            revision="f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db",
            base="FacebookAI/roberta-base",
            released=date(2025, 2, 25),
            links=[
                Link(  # the technical report of APOLLO
                    kind="report",
                    url="https://github.com/fakespot-ai/apollodft/blob/main/apollo-text.md",
                ),
                Link(kind="demo", url="https://huggingface.co/spaces/fakespot-ai/ai-text-detector"),
            ],
            license="Apache-2.0",
            batch_size=128,
            mixed=False,
            ai_index=1,
            temperature=1.0,
            dtype="float32",
            autocast=None,
            max_length=512,
            cut=0.5,  # the argmax its pipeline returns
        )

    def clean(self, text: str) -> str:
        for pattern, to, flags in MARKDOWN:
            text = re.sub(pattern, to, text, flags=flags)
        text = unescape(text)
        for old in ["\n", "\t", "^M", "\r"]:
            text = text.replace(old, " ")
        return re.sub(" +", " ", text.replace(" ,", ","))
