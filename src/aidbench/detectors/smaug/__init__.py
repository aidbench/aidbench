"""Smaug AI Text Detector E4B (Abacus.AI) as `analyze` of its `modeling_detector.py` labels a text:
- `norm_text` (`prep.py`), then the first `max_tokens` tokens split into windows of `max_length`
  (a start token and 511 tokens) every `window_step` tokens, the last ending with the text. Its
  tokenizer adds no BOS, so, as in `analyze`, the text's first token is the start token;
- every window fed twice, padded on the right; the token head is read on the second copy, the
  window head at the last real token;
- a token's two distributions are averaged over the windows that cover it, then decoded by
  `scoring_params`: with `lambda` 0 and `l_min` 1 its CRF is a per-token argmax, so a sentence
  vote and the character share of each class are all that is left.

Its verdict: human when the human share is at least `human_min_fraction`, ai when the generated
share is at least `ai_min_fraction`, else mixed. `score` is the generated share plus half the
assisted share, its scalar for fixed-FPR rows; `amount` is one minus the human share. A text
that cleaning empties is all human: score and amount 0."""

from datetime import date

import numpy as np
import polars as pl
import torch
from transformers import GemmaTokenizer

from aidbench.detector import Desc, Detector, Link
from aidbench.detectors.smaug.model import SmaugModel
from aidbench.detectors.smaug.prep import (
    features,
    fractions,
    norm_text,
    sentence_ids,
    sentence_vote,
    token_bounds,
    unaries,
)


class SmaugDesc(Desc, frozen=True):
    repo: str
    revision: str
    max_length: int  # a window with its start token


# the forward passes of the texts' windows (ids, mask), each window's (text, start, tokens with
# its start token), and each text's token widths and sentences
type Batch = tuple[
    list[tuple[torch.Tensor, torch.Tensor]], np.ndarray, list[np.ndarray], list[np.ndarray]
]


class Smaug(Detector[Batch]):
    def desc(self) -> SmaugDesc:
        return SmaugDesc(
            variant="e4b",
            version=1,
            name="Smaug E4B",
            size="4B",
            repo="abacusai/Smaug-AI-Text-Detector-E4B",
            revision="b8060e1fef0bf5241991cd0a4dccdfd3a4820dd9",
            base="google/gemma-4-E4B-it",
            released=date(2026, 11, 24),
            links=[
                Link(
                    kind="blog",
                    url="https://blog.abacus.ai/blog/2026/11/24/smaug-ai-text-detector",
                ),
                Link(
                    kind="demo",
                    url="https://huggingface.co/spaces/abacusai/Smaug-AI-Text-Detector-E4B",
                ),
            ],
            license="Apache-2.0",
            batch_size=16,  # texts per predict, and windows per forward pass
            mixed=True,
            max_length=512,
        )

    def load(self, device: torch.device) -> None:
        desc = self.desc()
        # its config names its own classes, so `AutoTokenizer` would ask for its remote code
        self.tokenizer = GemmaTokenizer.from_pretrained(desc.repo, revision=desc.revision)
        self.model = SmaugModel.from_pretrained(
            desc.repo, revision=desc.revision, dtype=torch.bfloat16
        )
        self.model.to(device).eval()
        cfg = self.model.config
        self.params = cfg.scoring_params
        if (self.params["lambda"], self.params["gamma"], self.params["l_min"]) != (0.0, 0.0, 1):
            raise ValueError(f"{desc.repo}: its CRF and run merging are not built")
        if desc.max_length != cfg.window_tokens:
            raise ValueError(f"{desc.repo}: its windows are {cfg.window_tokens} tokens")
        self.step = cfg.window_step
        self.cap = cfg.max_tokens
        levels = torch.linspace(0, 1, cfg.num_share_buckets)
        # a window's AI share bucket as human / assisted / generated
        self.phi = torch.stack(
            [
                torch.clamp(1 - 2 * levels, min=0),
                torch.clamp(1 - 2 * (levels - 0.5).abs(), min=0),
                torch.clamp(2 * levels - 1, min=0),
            ],
            dim=1,
        ).to(device)

    def prepare(self, texts: list[str]) -> Batch:
        size = self.desc().max_length - 1  # text tokens of a window
        windows, where, widths, sentences = [], [], [], []
        for j, raw in enumerate(texts):
            text = norm_text(raw)
            enc = self.tokenizer(text, return_offsets_mapping=True, verbose=False)
            ids = list(enc["input_ids"])[: self.cap + 1]
            offsets = list(enc["offset_mapping"])
            body = ids[1:]
            n = len(body)
            if n == 0:
                widths.append(np.zeros(0))
                sentences.append(np.zeros(0, dtype=np.int64))
                continue
            bounds = token_bounds(n, text, offsets[1 : len(ids)])
            widths.append(np.diff(bounds))
            sentences.append(sentence_ids(text, bounds))
            first = [0] if n <= size else [*range(0, n - size, self.step), n - size]
            for start in first:
                window = ids[:1] + body[start : start + size]
                windows.append(window + window[1:])  # twice; labels are read on the second copy
                where.append((j, start, len(window)))
        passes = []
        step = self.desc().batch_size
        for first in range(0, len(windows), step):
            batch = windows[first : first + step]
            width = max(len(w) for w in batch)
            ids = torch.full((len(batch), width), self.tokenizer.pad_token_id)
            mask = torch.zeros_like(ids)
            for r, window in enumerate(batch):
                ids[r, : len(window)] = torch.tensor(window, dtype=torch.long)
                mask[r, : len(window)] = 1
            passes.append((ids, mask))
        return passes, np.asarray(where, np.int64).reshape(-1, 3), widths, sentences

    def predict(self, batch: Batch) -> pl.DataFrame:
        passes, where, widths, sentences = batch
        longest = max(len(w) for w in widths)
        token_sum = np.zeros((len(widths), longest, 3))
        window_sum, count = np.zeros_like(token_sum), np.zeros((len(widths), longest))
        window = iter(where.tolist())
        for ids, mask in passes:
            with torch.inference_mode():
                out = self.model(input_ids=ids, attention_mask=mask)
                probs = torch.softmax(out.token_logits.float(), dim=-1).cpu().numpy()
                prior = torch.softmax(out.window_logits.float(), dim=-1) @ self.phi
                prior = (prior / prior.sum(dim=1, keepdim=True)).cpu().numpy()
            for k in range(len(ids)):
                j, at, half = next(window)  # half: the window with its start token
                token_sum[j, at : at + half - 1] += probs[k, half : 2 * half - 1]
                window_sum[j, at : at + half - 1] += prior[k]
                count[j, at : at + half - 1] += 1
        shares = np.zeros((len(widths), 3))
        shares[:, 0] = 1.0  # a text with no tokens: all human, so score and amount are 0
        for j, (w, s) in enumerate(zip(widths, sentences, strict=True)):
            n = len(w)
            if n == 0:
                continue
            seen = np.maximum(count[j, :n, None], 1)
            x = features(token_sum[j, :n] / seen, window_sum[j, :n] / seen)
            labels = sentence_vote(unaries(x, self.params).argmax(1), s)
            shares[j] = fractions(labels, np.concatenate([[0.0], np.cumsum(w)]))
        human, assisted, generated = (pl.col(c) for c in ("human", "assisted", "generated"))
        frame = pl.DataFrame(shares, schema=["human", "assisted", "generated"], orient="row")
        return frame.select(
            score=generated + 0.5 * assisted,
            amount=1 - human,
            verdict=pl.when(human >= self.params["human_min_fraction"])
            .then(pl.lit("human"))
            .when(generated >= self.params["ai_min_fraction"])
            .then(pl.lit("ai"))
            .otherwise(pl.lit("mixed")),
        )
