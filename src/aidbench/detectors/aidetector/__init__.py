"""AI Detector 0.8B ("Ginger Nut", matthewagi), Qwen3.5-0.8B token attribution, at Repeat2 as all
its published numbers: the raw text, the ids of the pinned Qwen3.5-0.8B tokenizer twice in one
sequence, a label per token of the second copy (`model.py`).

`score` is 1 - the mean P(Human) over tokens, `amount` the character share of tokens labelled
Assisted or Generated (its OpAI-Bench readout). Its code has no document verdict; ai is `amount`
at `cut` or above, the rule its card scores VUB by (60%). A blank text, which its runner refuses,
scores `EMPTY`, human."""

from datetime import date

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from aidbench.detector import Desc, Detector, Link
from aidbench.detectors.aidetector.model import Ginger

POSITIONS = 65_536  # padded positions per forward pass, the batch budget of its GPU runner
HUMAN = 0  # labels: Human, Assisted, Generated
EMPTY = 0.0  # the score and amount of a blank text


class AiDetectorDesc(Desc, frozen=True):
    repo: str
    revision: str
    tokenizer: str  # the base model's, which the repo does not ship
    tokenizer_revision: str
    copies: int  # the text this many times in one sequence, the last copy scored
    cut: float  # on `amount`
    max_length: int  # original tokens; longer texts are truncated


class AiDetector(Detector[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def desc(self) -> AiDetectorDesc:
        return AiDetectorDesc(
            variant="0.8b",
            version=1,
            name="AI Detector 0.8B",
            size="0.8B",
            repo="matthewagi/AI-Detector-0.8B",
            revision="7acaf565f8a72962de3a77a9d199f8d5788348b8",
            base="Qwen/Qwen3.5-0.8B",
            released=date(2026, 11, 25),
            links=[  # the author's benchmark notes, of this model and the 35B
                Link(
                    kind="report",
                    url="https://huggingface.co/matthewagi/AI-Detector-35BA3B/blob/main/benchmark.md",
                )
            ],
            license="CC-BY-NC-SA-4.0",
            batch_size=32,
            mixed=False,
            tokenizer="Qwen/Qwen3.5-0.8B",
            tokenizer_revision="2fc06364715b967f1860aea9cf38778875588b17",
            copies=2,  # Repeat2: every published number
            cut=0.6,  # AI at 60% Assisted + Generated characters, its card's VUB rule
            max_length=2048,  # our cap (its runner takes 32,768): bounds a batch's memory
        )

    def load(self, device: torch.device) -> None:
        desc = self.desc()
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            desc.tokenizer, revision=desc.tokenizer_revision
        )
        self.model = Ginger.load(desc.repo, desc.revision, device)

    def prepare(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The padded ids of each text's copies, its tokens' characters and its length."""
        desc = self.desc()
        enc = self.tokenizer(
            texts,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=desc.max_length,
            verbose=False,
        )
        ids = [
            row if text.strip() else [] for text, row in zip(texts, enc["input_ids"], strict=True)
        ]
        lengths = torch.tensor([len(row) for row in ids])
        longest = max(int(lengths.max()), 1)
        batch = torch.full((len(ids), longest * desc.copies), self.tokenizer.eos_token_id)
        chars = torch.zeros(len(ids), longest)
        for j, (row, spans) in enumerate(zip(ids, enc["offset_mapping"], strict=True)):
            batch[j, : len(row) * desc.copies] = torch.tensor(row * desc.copies)
            spans = spans[: len(row)]
            chars[j, : len(row)] = torch.tensor([end - b for b, end in spans], dtype=torch.float)
        return batch, chars, lengths

    def predict(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> pl.DataFrame:
        desc = self.desc()
        ids, chars, lengths = batch
        score, ai = np.full(len(ids), EMPTY), np.full(len(ids), EMPTY)
        real = torch.nonzero(lengths > 0).squeeze(1)
        step = max(POSITIONS // ids.shape[1], 1)  # the rows are of similar length
        for part in real.split(step):
            n = lengths[part]
            tokens = int(n.max())
            with torch.inference_mode():
                logits = self.model(ids[part, : tokens * desc.copies], n, desc.copies)
            seen = torch.arange(tokens, device=n.device) < n[:, None]
            human = logits.softmax(-1)[..., HUMAN].double()
            rows = part.cpu().numpy()
            score[rows] = (1 - (human * seen).sum(1) / n).cpu().numpy()
            weight = chars[part, :tokens].double() * seen
            labels = F.one_hot(logits.argmax(-1), 3).double()
            share = (labels * weight[..., None]).sum(1) / weight.sum(1, keepdim=True)
            ai[rows] = (1 - share[:, HUMAN]).cpu().numpy()
        return pl.DataFrame({"score": score, "amount": ai}).with_columns(
            verdict=self.binary(pl.col("amount") >= desc.cut)
        )
