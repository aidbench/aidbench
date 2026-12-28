"""Mesmer AI Detector 4B and 9B (mesmertech) as `Detector.predict` of its `mesmer_detector.py`
scores a text, the path its card's benchmark numbers come from:
- `normalize_text` (`prep.py`), the ids of its tokenizer without special tokens, the first
  `max_length` - 1 of them and EOS;
- a Qwen3.5 text tower over the right-padded batch under bf16 autocast;
- its document head in fp32 on the last token's state: P(human), P(ai), P(ai_edited).

Its verdict (`policy.json`): ai when P(ai) >= P(ai_edited) and P(ai) + P(ai_edited) / 2 is at
least `t_ai`, else AI-edited, mixed here, when 1 - P(human) is at least `t_edited`, else human.
`score` is P(ai) + P(ai_edited) / 2, the scalar its AI rule thresholds. Its sentence head and
`analyze` (windows over long texts) are not run: no `amount`."""

from abc import abstractmethod
from datetime import date

import polars as pl
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from aidbench.detector import Desc, Detector, Link
from aidbench.detectors.mesmer.model import MesmerModel

LINKS = [  # of both models
    Link(kind="blog", url="https://news.ycombinator.com/item?id=50381455"),
    Link(kind="demo", url="https://mesmer.tools/free-tools/ai-text-detector"),
]


class MesmerDesc(Desc, frozen=True):
    repo: str
    revision: str
    int8: bool  # the int8 weights, the ones its card's numbers use
    max_length: int  # tokens with EOS; longer texts are truncated


class Mesmer(Detector[tuple[torch.Tensor, torch.Tensor]]):
    @abstractmethod
    def desc(self) -> MesmerDesc: ...

    def load(self, device: torch.device) -> None:
        from aidbench.detectors.mesmer.prep import normalize_text  # it imports emoji

        self.normalize = normalize_text
        desc = self.desc()
        cfg = MesmerModel.config(desc.repo, desc.revision, "config.json")
        if desc.max_length != cfg["detector"]["max_len"]:
            raise ValueError(f"{desc.repo}: its texts are {cfg['detector']['max_len']} tokens")
        self.eos, self.pad = cfg["eos_id"], cfg["pad_id"]
        policy = MesmerModel.config(desc.repo, desc.revision, "policy.json")
        self.t_ai, self.t_edited = policy["t_ai"], policy["t_edited"]
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            desc.repo, revision=desc.revision
        )
        self.model = MesmerModel.load(desc.repo, desc.revision, desc.int8, device)

    def prepare(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """The padded ids and their lengths; a text that cleaning empties is EOS alone."""
        desc = self.desc()
        enc = self.tokenizer(
            [self.normalize(t) for t in texts], add_special_tokens=False, verbose=False
        )
        ids = [torch.tensor([*row[: desc.max_length - 1], self.eos]) for row in enc["input_ids"]]
        lengths = torch.tensor([len(row) for row in ids])
        return pad_sequence(ids, batch_first=True, padding_value=self.pad), lengths

    def predict(self, batch: tuple[torch.Tensor, torch.Tensor]) -> pl.DataFrame:
        with torch.inference_mode():
            logits = self.model(*batch)
        p = logits.softmax(-1).double().cpu().numpy()
        human, ai, edited = pl.col("human"), pl.col("ai"), pl.col("edited")
        score = ai + 0.5 * edited
        says_ai = (ai >= edited) & (score >= self.t_ai)
        return pl.DataFrame({"human": p[:, 0], "ai": p[:, 1], "edited": p[:, 2]}).select(
            score=score,
            verdict=pl.when(says_ai)
            .then(pl.lit("ai"))
            .when(1 - human >= self.t_edited)
            .then(pl.lit("mixed"))
            .otherwise(pl.lit("human")),
        )


class Mesmer4b(Mesmer):
    def desc(self) -> MesmerDesc:
        return MesmerDesc(
            variant="4b",
            version=1,
            name="Mesmer 4B",
            size="4B",
            repo="mesmertech/mesmer-ai-detector-4b",
            revision="3bd3fa3ccb92a55bd9492f6eee981b5aec004af7",
            base="Qwen/Qwen3.5-4B-Base",
            released=date(2026, 11, 5),
            links=LINKS,
            license="CC-BY-NC-SA-4.0",
            batch_size=16,  # its 16,384-token budget at full length
            mixed=True,
            int8=True,
            max_length=1024,  # the first 1,023 tokens and EOS, its `predict`
        )


class Mesmer9b(Mesmer):
    def desc(self) -> MesmerDesc:
        return MesmerDesc(
            variant="9b",
            version=1,
            name="Mesmer 9B",
            size="9B",
            repo="mesmertech/mesmer-ai-detector-9b",
            revision="27483f365c703c8706a45a40355f55b8f93f7014",
            base="Qwen/Qwen3.5-9B-Base",
            released=date(2026, 11, 5),
            links=LINKS,
            license="CC-BY-NC-SA-4.0",
            batch_size=16,  # its 16,384-token budget at full length
            mixed=True,
            int8=True,
            max_length=1024,  # the first 1,023 tokens and EOS, its `predict`
        )
