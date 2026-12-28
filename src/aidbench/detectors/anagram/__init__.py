"""Anagram 0.4B and 0.8B (Sun, Finlayson & Min, 2026-12), run on the inference code of
cal-data-audit/anagram-detector's main branch at a29ce244492a6065471a55cbf74bfb9c097f25c1, copied
unchanged into `runtime/` (no license stated); the weights are a branch per model.

How it scores a text, as its `Detector.detect` does:
- its preprocessing (`training_passages`) renders the text and cuts it into passages where it
  drops a block (code, a table, a repeated block); each passage is typography normalized;
- windows of 512 tokens at stride 256 over a passage; per token the token logits and a log-prior
  from the window's AI-share bucket, averaged over its windows, and the window's mixed log-odds
  weighted towards its centre;
- a three-state CRF (`decode`), a majority vote per sentence: Human, AI-assisted or AI-generated
  per character; the passages' characters pooled.

Its functions run as they are; only the batching is ours: `detect` batches the windows of one
text, `predict` those of every passage of a batch of texts. Its runtime refuses a text under 50
words or one its fasttext model does not call English; we score every text: no language check,
and a text its preprocessing leaves no passage of is one passage, typography normalized.

`score` is the CRF's posterior AI share (assisted at half), `amount` the share of AI characters
(assisted at half), `verdict` its own: human, mixed or ai. A text with no tokens scores `EMPTY`,
human."""

from abc import abstractmethod
from datetime import date
from types import ModuleType

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from transformers import PreTrainedTokenizerBase

from aidbench.detector import Desc, Detector, Link

EMPTY = 0.0  # the score and amount of a text with no tokens
VERDICTS = {"Human": "human", "Mixed": "mixed", "AI": "ai"}
LINKS = [  # of both models
    Link(kind="report", url="https://anagram.cal-data-audit.org/"),
    Link(kind="code", url="https://github.com/cal-data-audit/anagram"),
    Link(kind="demo", url="https://huggingface.co/spaces/hugging-apps/anagram-detector"),
]


class AnagramDesc(Desc, frozen=True):
    repo: str
    revision: str  # the commit of the model's branch
    max_length: int  # tokens per passage, our cap (its runtime has none)
    window_batch: int  # windows per forward pass


class Anagram(Detector[tuple[dict[str, np.ndarray], int]]):
    @abstractmethod
    def desc(self) -> AnagramDesc: ...

    def load(self, device: torch.device) -> None:
        from aidbench.detectors.anagram.runtime import inference

        desc = self.desc()
        self.inference: ModuleType = inference
        self.runtime = inference.Detector(
            desc.repo, str(device), desc.window_batch, revision=desc.revision
        )
        self.tokenizer: PreTrainedTokenizerBase = self.runtime.tokenizer  # ty: ignore[invalid-assignment]

    def passages(self, text: str) -> list[str]:
        """Its passages of `text`, or the whole text typography normalized if it leaves none."""
        try:
            views, _ = self.inference.training_passages(text, "rendered_prose")
        except RecursionError:
            views = []
        return [view.text for view, _ in views] or [self.inference.normalize(text)]

    def prepare(self, texts: list[str]) -> tuple[dict[str, np.ndarray], int]:
        """Every passage's ids in one row; per passage its text's row and token bounds; per token
        its sentence, and the characters and non-space characters it labels; the count of texts."""
        desc = self.desc()
        ids, passages, sentence, owned, solid = [], [], [], [], []
        start = 0
        for row, text in enumerate(texts):
            for passage in self.passages(text):
                enc = self.tokenizer(
                    passage,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                    return_attention_mask=False,
                    truncation=False,
                )
                offsets = np.asarray(enc["offset_mapping"], np.int64).reshape(-1, 2)
                if len(offsets) > desc.max_length:
                    offsets = offsets[: desc.max_length]
                    passage = passage[: offsets[-1, 1]]
                n = len(offsets)
                if not n:
                    continue
                # a character is the last token's starting at or before it, as in `_score_passage`
                owner = np.maximum(
                    np.searchsorted(offsets[:, 0], np.arange(len(passage)), side="right") - 1, 0
                )
                nonspace = np.fromiter((not c.isspace() for c in passage), bool, len(passage))
                ids.append(np.asarray(enc["input_ids"][:n], np.int64))
                sentence.append(self.inference._sentence_ids(passage, offsets))
                owned.append(np.bincount(owner, minlength=n))
                solid.append(np.bincount(owner[nonspace], minlength=n))
                passages.append((row, start, start + n))
                start += n
        empty = np.zeros(0, np.int64)
        enc = {
            "ids": np.concatenate([empty, *ids]),
            "passages": np.asarray(passages, np.int64).reshape(-1, 3),
            "sentence": np.concatenate([empty, *sentence]),
            "owned": np.concatenate([empty, *owned]),
            "solid": np.concatenate([empty, *solid]),
        }
        return enc, len(texts)

    @torch.inference_mode()
    def features(self, ids: np.ndarray, passages: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`Detector._features` over the windows of every passage at once: per token the token
        logits and segment log-priors averaged over the windows that hold it [N, 6], and the
        mixed log-odds weighted towards each window's centre [N]."""
        inference, heads, info = self.inference, self.runtime.heads, self.runtime.meta
        windows = [
            (a + s, a + e)
            for _, a, b in passages
            for s, e in inference._windows(b - a, info["window"], info["stride"])
        ]
        n = len(ids)
        tok, seg = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
        count, mix, mix_weight = (np.zeros(n, np.float32) for _ in range(3))
        step = self.desc().window_batch
        for k in range(0, len(windows), step):
            batch = windows[k : k + step]
            hidden, pooled = self.runtime._encode_windows(ids, batch)
            token_logits = F.linear(hidden, heads["token_head.weight"]).cpu().numpy()
            segment = F.linear(pooled, heads["segment_head.weight"], heads["segment_head.bias"])
            mixed = F.linear(pooled, heads["mixed_head.weight"], heads["mixed_head.bias"])
            prior = torch.softmax(segment, -1).cpu().numpy().astype(np.float64) @ inference._PHI.T
            log_prior = np.log(np.maximum(prior / prior.sum(1, keepdims=True), 1e-6))
            log_prior = log_prior.astype(np.float32)
            log_odds = (mixed[:, 1] - mixed[:, 0]).cpu().numpy()
            for r, (a, b) in enumerate(batch):
                size = b - a
                tok[a:b] += token_logits[r, :size]
                seg[a:b] += log_prior[r]
                count[a:b] += 1
                centre = 1 - np.abs(np.arange(size) - (size - 1) / 2) / ((size + 1) / 2)
                mix[a:b] += centre * log_odds[r]
                mix_weight[a:b] += centre
        c = np.maximum(count, 1)[:, None]
        return np.concatenate([tok / c, seg / c], 1), mix / np.maximum(mix_weight, 1e-6)

    def predict(self, batch: tuple[dict[str, np.ndarray], int]) -> pl.DataFrame:
        inference, crf = self.inference, self.runtime.crf
        enc, texts = batch
        passages, sentence, owned, solid = (
            enc[k] for k in ("passages", "sentence", "owned", "solid")
        )
        x, mixed = self.features(enc["ids"], passages)
        counts = np.zeros((texts, 3), np.int64)  # characters labelled human, assisted, ai
        posterior, chars = np.zeros(texts), np.zeros(texts)  # over non-space characters
        for row, a, b in passages:
            unary = inference._unary(x[a:b], crf)
            path, marginals = inference.decode(unary, mixed[a:b], crf["lambda"], crf["gamma"])
            labels = inference._merge_short(
                inference._sentence_vote(path, sentence[a:b]), crf["l_min"]
            )
            counts[row] += np.bincount(labels, weights=owned[a:b], minlength=3).astype(np.int64)
            posterior[row] += (marginals[:, 2] + 0.5 * marginals[:, 1]) @ solid[a:b]
            chars[row] += solid[a:b].sum()
        total = counts.sum(1)
        seen = total > 0
        score, amount = np.full(texts, EMPTY), np.full(texts, EMPTY)
        score[seen] = posterior[seen] / np.maximum(chars[seen], 1)
        amount[seen] = (counts[seen, 2] + 0.5 * counts[seen, 1]) / total[seen]
        verdict = [
            VERDICTS[inference._fitted_verdict(c)] if t else "human"
            for c, t in zip(counts, total, strict=True)
        ]
        return pl.DataFrame({"score": score, "amount": amount, "verdict": verdict})


class Anagram04b(Anagram):
    def desc(self) -> AnagramDesc:
        return AnagramDesc(
            variant="0.4b",
            version=1,
            name="Anagram 0.4B",
            size="0.4B",
            repo="cal-data-audit/anagram-detector",
            revision="68493e3c88e4ff439c3d73a3d28a55f0ba00657c",  # 2026-11-28-400m-ettin_research
            base="jhu-clsp/ettin-encoder-400m",
            released=date(2026, 12, 17),
            links=LINKS,
            license="none stated",
            batch_size=64,
            mixed=True,
            max_length=131072,  # cuts no eval text
            window_batch=64,
        )


class Anagram08b(Anagram):
    def desc(self) -> AnagramDesc:
        return AnagramDesc(
            variant="0.8b",
            version=1,
            name="Anagram 0.8B",
            size="0.8B",
            repo="cal-data-audit/anagram-detector",
            revision="6d06a7d82b291b8aea67d1bafd844981b0945857",  # 2026-11-28-0.8b-qwen3.5_research
            base="Qwen/Qwen3.5-0.8B-Base",
            released=date(2026, 12, 17),
            links=LINKS,
            license="none stated",
            batch_size=64,
            mixed=True,
            max_length=131072,  # cuts no eval text
            window_batch=32,
        )
