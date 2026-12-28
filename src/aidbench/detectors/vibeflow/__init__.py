"""VibeFlow AI Slop (VibeFlow, YC S25) as `analyze_many` of its `pytorch/detector.py` scores a
text, the PyTorch path of its card:
- `clean` (`prep.py`), the ids of its tokenizer without special tokens, the first
  `max_length` - 1 of them and EOS;
- each text right-padded with EOS to a multiple of 64 tokens, its fixed inference shapes, and run
  through the Qwen3.5-4B tower with its LoRA adapters under bf16 autocast;
- its head in fp32 on the last token's state: Human, AI, AI-assisted logits.

`score` is its margin, logsumexp(AI, AI-assisted) minus Human. Its verdict (`policy.json`, the
balanced setting): none under `min_words` words (`len(text.split())` of the raw text); human when
the margin is at most the cut of the text's word bin; else ai when the AI logit is at least the
AI-assisted one, mixed when not. No `amount`."""

from datetime import date

import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from aidbench.detector import Desc, Detector, Link
from aidbench.detectors.vibeflow.prep import clean

SHAPE = 64  # padded lengths are a multiple of it, its `fixed_inference_shapes`


class VibeflowDesc(Desc, frozen=True):
    repo: str
    revision: str
    max_length: int  # tokens with EOS; longer texts are truncated


class Vibeflow(Detector[tuple[torch.Tensor, torch.Tensor, np.ndarray]]):
    def desc(self) -> VibeflowDesc:
        return VibeflowDesc(
            variant="4b",
            version=1,
            name="VibeFlow AI Slop",
            size="4B",
            repo="vibeflowai/ai-slop",
            revision="69a0aa0dd53a00dae27df8760af52ca2e9630b59",
            base="Qwen/Qwen3.5-4B-Base",
            released=date(2026, 12, 4),
            links=[Link(kind="demo", url="https://vibeflow.ai/ai-detector/")],
            license="Apache-2.0",
            batch_size=8,  # its 8,192-token budget at full length
            mixed=True,
            max_length=1024,
        )

    def load(self, device: torch.device) -> None:
        from aidbench.detectors.vibeflow.model import BACKBONE, VibeflowModel  # it imports peft

        desc = self.desc()
        cfg = VibeflowModel.config(desc.repo, desc.revision, "pytorch/config.json")
        if cfg["max_len"] != desc.max_length:
            raise ValueError(f"{desc.repo}: its texts are {cfg['max_len']} tokens")
        self.eos = cfg["eos"]
        policy = VibeflowModel.config(desc.repo, desc.revision, "pytorch/policy.json")
        setting = policy["decision"]
        self.min_words = policy["min_words"]
        self.breaks = policy["word_breaks"]
        self.cuts = [policy["word_cutoffs"][setting][str(b)] for b in range(len(self.breaks) + 1)]
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            desc.repo, revision=desc.revision, subfolder=BACKBONE
        )
        self.model = VibeflowModel.load(desc.repo, desc.revision, policy["weights"], device)

    def prepare(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """The padded ids, their lengths and the words of each raw text."""
        desc = self.desc()
        enc = self.tokenizer([clean(t) for t in texts], add_special_tokens=False, verbose=False)
        ids = [[*row[: desc.max_length - 1], self.eos] for row in enc["input_ids"]]
        lengths = torch.tensor([len(row) for row in ids])
        width = SHAPE * -(-int(lengths.max()) // SHAPE)
        batch = torch.full((len(ids), width), self.eos)
        for j, row in enumerate(ids):
            batch[j, : len(row)] = torch.tensor(row, dtype=torch.long)
        return batch, lengths, np.array([len(t.split()) for t in texts])

    def predict(self, batch: tuple[torch.Tensor, torch.Tensor, np.ndarray]) -> pl.DataFrame:
        ids, lengths, words = batch
        with torch.inference_mode():
            z = self.model(ids, lengths).double().cpu().numpy()
        margin = np.logaddexp(z[:, 1], z[:, 2]) - z[:, 0]
        cut = np.array(self.cuts)[np.searchsorted(self.breaks, words, side="right")]
        verdict = np.where(margin <= cut, "human", np.where(z[:, 1] >= z[:, 2], "ai", "mixed"))
        short = words < self.min_words
        return pl.DataFrame(
            {
                "score": margin,
                "verdict": [None if s else v for s, v in zip(short, verdict, strict=True)],
            },
            schema={"score": pl.Float64, "verdict": pl.String},
        )
