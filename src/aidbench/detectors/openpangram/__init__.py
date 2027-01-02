"""OpenPangram 2B and 0.8B (sandeshrajx), Pangram 4 reproduced on Qwen3.5 over the text twice."""

from abc import abstractmethod
from datetime import date

import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from aidbench.detector import Desc, Detector, Link
from aidbench.detectors.openpangram.model import OpenPangramModel
from aidbench.detectors.openpangram.prep import clean_text

AI = 2  # token classes: Human, AI-Assisted, AI-Generated


class OpenPangramDesc(Desc, frozen=True):
    repo: str
    revision: str
    max_length: int  # tokens of one copy; longer texts are truncated


# the texts with tokens: ids twice, mask, lengths, their rows; and the count of all texts
type Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]


class OpenPangram(Detector[Batch]):
    @abstractmethod
    def desc(self) -> OpenPangramDesc: ...

    @abstractmethod
    def readout(self) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
        """The AI degree, where it says human, and where it says ai if not human."""

    def clean(self, text: str) -> str:
        """The text as the model reads it."""
        return text

    def load(self, device: torch.device) -> None:
        desc = self.desc()
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            desc.repo, revision=desc.revision
        )
        self.model = OpenPangramModel.load(desc.repo, desc.revision, device)

    @staticmethod
    def expectation(logits: torch.Tensor) -> np.ndarray:
        """The expected bin over the top bin, its `softExpectation`."""
        p = logits.float().softmax(-1).double()
        bins = torch.arange(p.shape[-1], device=p.device, dtype=p.dtype)
        return ((p @ bins) / (p.shape[-1] - 1)).cpu().numpy()

    def prepare(self, texts: list[str]) -> Batch:
        desc = self.desc()
        enc = self.tokenizer(
            [self.clean(text) for text in texts],
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        ids = [
            [i for i, (a, b) in zip(row, spans, strict=True) if a != b][: desc.max_length]
            for row, spans in zip(enc["input_ids"], enc["offset_mapping"], strict=True)
        ]
        real = [j for j, row in enumerate(ids) if row]
        lengths = [len(ids[j]) for j in real]
        pad = self.tokenizer.eos_token_id  # masked, past both copies
        batch = torch.full((len(real), 2 * max(lengths, default=0)), pad)
        mask = torch.zeros_like(batch)
        for r, j in enumerate(real):
            batch[r, : 2 * len(ids[j])] = torch.tensor(ids[j] * 2, dtype=torch.long)
            mask[r, : 2 * len(ids[j])] = 1
        rows = torch.tensor(real, dtype=torch.long)
        return batch, mask, torch.tensor(lengths, dtype=torch.long), rows, len(texts)

    def predict(self, batch: Batch) -> pl.DataFrame:
        ids, mask, n, rows, texts = batch
        heads = np.zeros((texts, 3))  # a text with no tokens stays 0, human: its runners refuse it
        if len(rows):
            with torch.inference_mode():
                score, segment, token = self.model(ids, mask, n)
                seen = torch.arange(token.shape[1], device=n.device) < n[:, None]
                is_ai = (token.argmax(-1) == AI) & seen
                pct = (100 * is_ai.sum(1).double() / n).cpu().numpy()
            heads[rows.cpu().numpy()] = np.stack(
                [self.expectation(segment), self.expectation(score), pct], axis=1
            )
        degree, human, ai = self.readout()
        return pl.DataFrame(heads, schema=["segment", "bucket", "pct"]).select(
            score=degree,
            verdict=pl.when(human)
            .then(pl.lit("human"))
            .when(ai)
            .then(pl.lit("ai"))
            .otherwise(pl.lit("mixed")),
            amount=degree,
        )


class OpenPangram08b(OpenPangram):
    """OpenPangram-0.8B as its card runs it:
    - the PyTorch snippet of its README: the ids without special tokens, tokens with an empty offset
      dropped, the first `max_length` kept, the text twice in one sequence (Repeat2) in bf16;
    - the readout of its `browser_demo.html`, the only document readout it ships (its `detect.py`
      and `calibration.json` are Greyscope's, another model): the AI degree is 0.6 times the
      expected segment bin plus 0.4 times the expected score bucket, each over its top bin, clipped
      to [0, 1]; the AI share is the share of tokens whose top class is AI-Generated."""

    def desc(self) -> OpenPangramDesc:
        return OpenPangramDesc(
            variant="0.8b",
            version=1,
            name="OpenPangram-0.8B",
            size="0.8B",
            repo="sandeshrajx/openpangram-0.8b",
            revision="6c0d1511a3654daa17e17e35ad396c4143bec642",
            base="Qwen/Qwen3.5-0.8B",
            released=date(2026, 12, 9),
            links=[
                Link(
                    kind="demo",
                    url="https://huggingface.co/spaces/sandeshrajx/openpangram-0.8b-demo",
                )
            ],
            license="Apache-2.0",
            batch_size=32,
            mixed=True,
            max_length=384,  # its README and demo
        )

    def readout(self) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
        degree = (0.6 * pl.col("segment") + 0.4 * pl.col("bucket")).clip(0, 1)
        pct = pl.col("pct")
        return degree, (degree < 0.2) & (pct < 10), (degree > 0.65) | (pct > 60)


class OpenPangram2b(OpenPangram):
    """As its `detect.py`, plus the second copy of the text, which it omits by mistake."""

    def desc(self) -> OpenPangramDesc:
        return OpenPangramDesc(
            variant="2b",
            version=1,
            name="OpenPangram-2B",
            size="2B",
            repo="sandeshrajx/openpangram-2b",
            revision="41b2e5f67f6233ce95a74827b57b4ec98ac902f1",
            base="Qwen/Qwen3.5-2B-Base",
            released=date(2026, 9, 21),
            license="Apache-2.0",
            batch_size=32,
            mixed=True,
            max_length=512,  # its detect.py; it was trained on windows of up to 384
        )

    def clean(self, text: str) -> str:
        return clean_text(text)

    def readout(self) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
        degree = pl.col("segment")
        return degree, degree <= 0.25, degree >= 0.75
