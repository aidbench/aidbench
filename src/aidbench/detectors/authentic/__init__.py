"""Authentic v1 (mrgeorge), built for work writing and LinkedIn posts, as its server's V1 backend
scores a text (`server/backends.py`, `predict_windowed` of its `model/train.py`):
- `canonical3` (`prep.py`), the ids of its Qwen3.5-2B-Base tokenizer;
- windows of `window` tokens every `stride`, the last ending with the text; a text of at most
  `window` tokens is one window;
- each window through its model (`model.py`, a port of its MLX code): P(AI) and involvement as
  sigmoids of its document logits; a text's P(AI) is its highest window's, its involvement the
  mean over its windows.

`score` is P(AI), `amount` the involvement. Its verdict (`server/verdict.py`, the bands of its
`calibration.json`): none under `min_words` words (`len(text.split())` of the raw text); else the
bucket of the largest `min_words` at most the text's words scales P(AI) by its temperature,
sigmoid(logit(p) / T), rounded to 4 places; above the bucket's `ai_above` it says ai when the
involvement, rounded to 4 places, is at least `MIXED_INVOLVEMENT`, else mixed. Anything else is
human: its `unsure` band between `human_below` and `ai_above` is no flag either. A text with no
tokens scores `EMPTY` and has no verdict: its server never scores one."""

import json
import math
from datetime import date

import numpy as np
import polars as pl
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from aidbench.detector import Desc, Detector, Link
from aidbench.detectors.authentic.prep import canonical3

WINDOWS = 16  # windows per forward pass, its `predict_windowed` batch
MIXED_INVOLVEMENT = 0.5  # an AI flag below this involvement is mixed
EMPTY = 0.0  # the score of a text with no tokens


class AuthenticDesc(Desc, frozen=True):
    repo: str
    revision: str
    base: str  # the backbone under its LoRA, not in its repo
    base_revision: str
    window: int  # tokens of a window, its `MAX_TOKENS`
    stride: int  # tokens between window starts
    min_words: int  # fewer words get no verdict, its `MIN_WORDS`


# the forward passes of the texts' windows (ids, lengths), each window's text, each text's words
type Batch = tuple[list[tuple[torch.Tensor, torch.Tensor]], list[int], list[int]]


class Authentic(Detector[Batch]):
    def desc(self) -> AuthenticDesc:
        return AuthenticDesc(
            variant="2b",
            version=2,
            name="Authentic v1",
            size="2B",
            repo="mattneligeorge/authentic-v1",
            revision="062f2552a5470eadcc39f8ba31fb0e5db0ddbae4",
            base="Qwen/Qwen3.5-2B-Base",
            base_revision="b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
            released=date(2026, 12, 7),
            links=[
                Link(kind="blog", url="https://news.ycombinator.com/item?id=50906437"),
                Link(kind="code", url="https://github.com/mrgeorge/authentic"),
                Link(kind="demo", url="https://authentic.mattneligeorge.com/"),
            ],
            license="CC-BY-NC-SA-4.0",
            batch_size=16,
            mixed=True,
            window=512,
            stride=384,
            min_words=75,
        )

    def load(self, device: torch.device) -> None:
        from aidbench.detectors.authentic.model import AuthenticModel  # it imports peft

        desc = self.desc()
        cfg = json.loads(
            open(hf_hub_download(desc.repo, "config.json", revision=desc.revision)).read()
        )
        if (cfg["backbone"], cfg["max_tokens"], cfg["normalize"]) != (
            desc.base,
            desc.window,
            "canon-2",
        ):
            raise ValueError(
                f"{desc.repo}: trained on {cfg['backbone']}, {cfg['max_tokens']} tokens"
            )
        if not cfg["surprisal"] or cfg["involvement"] != "single":
            raise ValueError(f"{desc.repo}: only its surprisal, single-involvement run is built")
        path = hf_hub_download(desc.repo, "calibration.json", revision=desc.revision)
        calibration = json.loads(open(path).read())
        want = f"max over {desc.window}-token windows, stride {desc.stride}"
        if calibration["aggregation"]["250"] != want:
            raise ValueError(f"{desc.repo}: its bands are fitted on {calibration['aggregation']}")
        self.buckets = sorted(calibration["buckets"], key=lambda b: b["min_words"])
        if self.buckets[0]["min_words"] != desc.min_words:
            raise ValueError(
                f"{desc.repo}: its first bucket is {self.buckets[0]['min_words']} words"
            )
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            desc.base, revision=desc.base_revision
        )
        self.model = AuthenticModel.load(
            desc.repo, desc.revision, desc.base, desc.base_revision, 2.0, device
        )

    def windows(self, n: int) -> list[tuple[int, int]]:
        """[start, end) token windows: every `stride` tokens, the last one flush with the end."""
        size, stride = self.desc().window, self.desc().stride
        if n <= size:
            return [(0, n)]
        return [(s, s + size) for s in [*range(0, n - size, stride), n - size]]

    def verdict(self, p: float, involvement: float, words: int) -> str | None:
        if words < self.desc().min_words:
            return None
        bucket = [b for b in self.buckets if b["min_words"] <= words][-1]
        q = min(max(p, 1e-7), 1 - 1e-7)
        scaled = round(
            1 / (1 + math.exp(-(math.log(q) - math.log1p(-q)) / bucket["temperature"])), 4
        )
        if scaled > bucket["ai_above"]:
            return "ai" if round(involvement, 4) >= MIXED_INVOLVEMENT else "mixed"
        return "human"

    def prepare(self, texts: list[str]) -> Batch:
        enc = self.tokenizer(
            [canonical3(t) for t in texts], add_special_tokens=False, verbose=False
        )
        parts = [
            (j, s, e)
            for j, ids in enumerate(enc["input_ids"])
            if ids
            for s, e in self.windows(len(ids))
        ]
        parts.sort(key=lambda part: part[2] - part[1])  # its order: similar lengths per batch
        passes = []
        for first in range(0, len(parts), WINDOWS):
            batch = parts[first : first + WINDOWS]
            n = torch.tensor([e - s for _, s, e in batch])
            x = torch.zeros(len(batch), int(n.max()), dtype=torch.long)  # its padding: id 0
            for r, (j, s, e) in enumerate(batch):
                x[r, : e - s] = torch.tensor(enc["input_ids"][j][s:e], dtype=torch.long)
            passes.append((x, n))
        return passes, [j for j, _, _ in parts], [len(t.split()) for t in texts]

    def predict(self, batch: Batch) -> pl.DataFrame:
        passes, owners, words = batch
        p_ai, inv = np.full(len(words), -np.inf), np.zeros(len(words))
        count = np.zeros(len(words))
        owner = iter(owners)
        for x, n in passes:
            with torch.inference_mode():
                doc = self.model(x, n)
            for p, involvement in torch.sigmoid(doc).cpu().numpy().astype(np.float32):
                j = next(owner)
                p_ai[j] = max(p_ai[j], p)
                inv[j] += involvement
                count[j] += 1
        seen = count > 0
        p_ai[~seen] = EMPTY
        inv = np.where(seen, inv / np.maximum(count, 1), EMPTY)
        verdict = [
            self.verdict(float(p), float(i), w) if s else None
            for p, i, w, s in zip(p_ai, inv, words, seen, strict=True)
        ]
        return pl.DataFrame(
            {"score": p_ai, "verdict": verdict, "amount": inv},
            schema={"score": pl.Float64, "verdict": pl.String, "amount": pl.Float64},
        )
