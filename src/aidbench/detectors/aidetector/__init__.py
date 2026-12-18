"""AI Detector 0.8B ("Ginger Nut", matthewagi), Qwen3.5-0.8B token attribution, at Repeat2 as all
its published numbers: the raw text, the ids of the pinned Qwen3.5-0.8B tokenizer twice in one
sequence, a label per token of the second copy (`model.py`).

`score` is 1 - the mean P(Human) over tokens, `amount` the character share of tokens labelled
Assisted or Generated (its OpAI-Bench readout). Its code has no document verdict; ai is `amount`
at `cut` or above, the rule its card scores VUB by (60%). A blank text, which its runner refuses,
scores `EMPTY`, human."""

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from aidbench.detector import Detector, DetectorMeta
from aidbench.detectors.aidetector.model import Ginger

POSITIONS = 65_536  # padded positions per forward pass, the batch budget of its GPU runner
HUMAN = 0  # labels: Human, Assisted, Generated
EMPTY = 0.0  # the score and amount of a blank text


class AiDetectorMeta(DetectorMeta, frozen=True):
    repo: str
    revision: str
    tokenizer: str  # the base model's, which the repo does not ship
    tokenizer_revision: str
    copies: int  # the text this many times in one sequence, the last copy scored
    cut: float  # on `amount`
    max_length: int  # original tokens; longer texts are truncated


class AiDetector(Detector):
    def meta(self) -> AiDetectorMeta:
        return AiDetectorMeta(
            variant="0.8b",
            version=1,
            repo="matthewagi/AI-Detector-0.8B",
            revision="7acaf565f8a72962de3a77a9d199f8d5788348b8",
            reference="https://huggingface.co/matthewagi/AI-Detector-0.8B",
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
        meta = self.meta()
        self.device = device
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            meta.tokenizer, revision=meta.tokenizer_revision
        )
        self.model = Ginger.load(meta.repo, meta.revision, device)

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        meta = self.meta()
        texts = rows["text"].to_list()
        enc = self.tokenizer(
            texts,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=meta.max_length,
            verbose=False,
        )
        ids = [
            row if text.strip() else [] for text, row in zip(texts, enc["input_ids"], strict=True)
        ]
        lengths = torch.tensor([len(row) for row in ids])
        longest = max(int(lengths.max()), 1)
        batch = torch.full((len(ids), longest * meta.copies), self.tokenizer.eos_token_id)
        chars = torch.zeros(len(ids), longest)
        for j, (row, spans) in enumerate(zip(ids, enc["offset_mapping"], strict=True)):
            batch[j, : len(row) * meta.copies] = torch.tensor(row * meta.copies)
            spans = spans[: len(row)]
            chars[j, : len(row)] = torch.tensor([end - b for b, end in spans], dtype=torch.float)
        score, ai = np.full(len(ids), EMPTY), np.full(len(ids), EMPTY)
        real = torch.nonzero(lengths > 0).squeeze(1)
        step = max(POSITIONS // (longest * meta.copies), 1)  # the rows are of similar length
        for part in real.split(step):
            n = lengths[part].to(self.device)
            tokens = int(n.max())
            with torch.inference_mode():
                logits = self.model(
                    batch[part, : tokens * meta.copies].to(self.device), n, meta.copies
                )
            seen = torch.arange(tokens, device=self.device) < n[:, None]
            human = logits.softmax(-1)[..., HUMAN].double()
            score[part.numpy()] = (1 - (human * seen).sum(1) / n).cpu().numpy()
            weight = chars[part, :tokens].to(self.device).double() * seen
            labels = F.one_hot(logits.argmax(-1), 3).double()
            share = (labels * weight[..., None]).sum(1) / weight.sum(1, keepdim=True)
            ai[part.numpy()] = (1 - share[:, HUMAN]).cpu().numpy()
        says_ai = pl.col("amount") >= meta.cut
        return pl.DataFrame({"score": score, "amount": ai}).with_columns(
            verdict=pl.when(says_ai).then(pl.lit("ai")).otherwise(pl.lit("human"))
        )
