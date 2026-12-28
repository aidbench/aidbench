"""MAGE (Li et al., ACL 2024): Longformer-base, run as `deployment/utils.py` of its repo runs it:
`preprocess`, then machine-generated when the first logit is above the authors' cut. `score` is
that logit."""

import re
from datetime import date

import numpy as np
import torch

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link

SPECIAL = r"(\<pad\>)|(\<s\>)|(\<\/s\>)|(\<unk\>)|(\<\|endoftext\|\>)"
DETOKENIZE = [  # `_tokenization_norm`, in its order
    (" ,", ","),
    (" .", "."),
    (" ?", "?"),
    (" !", "!"),
    (" ;", ";"),
    (" '", "'"),
    (" \N{RIGHT SINGLE QUOTATION MARK} ", "'"),
    (" :", ":"),
    ("<newline>", "\n"),
    ("`` ", '"'),
    (" ''", '"'),
    ("''", '"'),
    (".. ", "... "),
    (" )", ")"),
    ("( ", "("),
    (" n't", "n't"),
    (" i ", " I "),
    (" i'", " I'"),
    ("\\'", "'"),
    ("\n ", "\n"),
]


class Mage(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="longformer-base",
            version=1,
            name="MAGE",
            size="149M",
            repo="yaful/MAGE",
            revision="0d82ca0fdf6ebef5babb813cc11bd8eb2552c846",
            base="allenai/longformer-base-4096",
            released=date(2024, 1, 18),
            links=[
                Link(
                    kind="paper",
                    url="https://aclanthology.org/2024.acl-long.3/",
                    title="Li et al., ACL 2024",
                ),
                Link(kind="code", url="https://github.com/yafuly/MAGE"),
            ],
            license="Apache-2.0",
            batch_size=16,  # 16 x 4,096 tokens fits
            mixed=False,
            ai_index=0,  # label 0 is machine-generated, 1 human-written
            temperature=1.0,
            dtype="float32",
            autocast=None,
            max_length=4096,  # its detect() truncates nothing: the model's limit
            cut=3.08583984375,  # `detect`: machine when -logits[0] < -3.0858
        )

    def load(self, device: torch.device) -> None:
        from cleantext import clean
        from sacremoses import MosesPunctNormalizer

        super().load(device)
        self.moses = MosesPunctNormalizer(lang="en", penn=True)
        self.cleantext = clean

    def clean(self, text: str) -> str:
        # `_rm_line_break`: line breaks become spaces, a leading stub line is dropped
        text = re.sub(r"(?:\\n)*\\n", r"\\n", text.replace("\n", "\\n"))
        text = re.sub(r"^.{0,3}\\n", "", text).replace("\\n", " ")
        # `_clean_text`
        text = self.moses.normalize(re.sub(SPECIAL, "", text))
        for old, new in DETOKENIZE:
            text = text.replace(old, new)
        text = self.cleantext(
            text.strip(),
            fix_unicode=True,
            to_ascii=True,
            lower=False,
            no_line_breaks=True,
            no_urls=True,
            no_emails=True,
            no_phone_numbers=True,
            replace_with_url="",
            replace_with_email="",
            replace_with_phone_number="",
            lang="en",
        )
        text = re.sub(r"[^ A-Za-z0-9.?!,:;\-\[\]\{\}\(\)\'\"]", "", text)
        text = re.sub(r"[-\[\]\{\}\(\)\'\"]{2,}", "", text)
        return " ".join(text.split())

    def score(self, logits: np.ndarray) -> np.ndarray:
        return logits[:, self.desc().ai_index]
