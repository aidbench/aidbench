"""voi-slop-detect (Voight-Kampff Labs), the public 4B and 380M releases: a one-logit sequence
classifier trained on the fraction of words a model changed, as its card runs it: `text.py`'s
cleanup, the first 512 tokens, `sigmoid(logit)` as the score, which is also `amount`.

Its verdict is the bands of its `bands.json`, the labels it was trained against: human below
`human_max`, ai at `generated_min` or above, mixed between. Its separate yes/no cut,
`flag_min`, is not used."""

from abc import abstractmethod
from datetime import date

import polars as pl
import torch

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link
from aidbench.detectors.voi.text import ascii_typography, blank_code_blocks


class VoiDesc(ClassifierDesc, frozen=True):
    human_max: float  # a score below it says human
    generated_min: float  # a score at or above it says ai; between the two, mixed


class Voi(Classifier):
    @abstractmethod
    def desc(self) -> VoiDesc: ...

    def clean(self, text: str) -> str:
        return blank_code_blocks(ascii_typography(text))

    def predict(self, batch: dict[str, torch.Tensor]) -> pl.DataFrame:
        desc = self.desc()
        score = pl.col("score")
        return (
            super()
            .predict(batch)
            .with_columns(
                amount=score,
                verdict=pl.when(score < desc.human_max)
                .then(pl.lit("human"))
                .when(score >= desc.generated_min)
                .then(pl.lit("ai"))
                .otherwise(pl.lit("mixed")),
            )
        )


class Voi4b(Voi):
    def desc(self) -> VoiDesc:
        return VoiDesc(
            variant="4b",
            version=1,
            name="voi-slop-detect 4B",
            size="4B",
            repo="VoightKampffLabs/voi-slop-detect-4B",
            revision="2d90d6364b6ea8686479ce8e3bb6237fec064c7d",
            base="Qwen/Qwen3.5-4B",
            released=date(2026, 11, 11),
            license="Apache-2.0",
            batch_size=32,
            mixed=True,
            ai_index=0,  # its one logit
            temperature=1.0,
            dtype="bfloat16",  # as its card runs it
            autocast=None,
            max_length=512,
            cut=None,  # the bands give the verdict
            human_max=0.15,
            generated_min=0.75,
        )


class Voi380m(Voi):
    def desc(self) -> VoiDesc:
        return VoiDesc(
            variant="380m",
            version=1,
            name="voi-slop-detect 380M",
            size="380M",
            repo="VoightKampffLabs/voi-slop-detect-380M",
            revision="a109d591b8b62541f362d873765900380b2bd0ea",
            base="dmis-lab/UltraBERT-380M",
            released=date(2026, 11, 17),
            links=[  # both run this model in a browser
                Link(kind="code", url="https://github.com/voightkampfflabs/slop-detect-extension"),
                Link(kind="demo", url="https://voightkampfflabs.github.io/slop-detector-demo/"),
            ],
            license="Apache-2.0",
            batch_size=64,
            mixed=True,
            ai_index=0,  # its one logit
            temperature=1.0,
            dtype="bfloat16",  # as slopdetect's eval ran it on a GPU
            autocast=None,
            max_length=512,
            cut=None,  # the bands give the verdict
            human_max=0.15,
            generated_min=0.75,
        )
