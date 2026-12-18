"""ParaTrace v10 as `Detector.predict` of its `detector.py` scores a text, at its defaults:
- `prepare` (`prep.py`), then the tokens split into windows of `max_length` that share `STRIDE`
  tokens, the last ending with the text;
- every window padded to `max_length` and never run alone in a forward pass, so a text's score
  does not depend on the texts batched with it;
- a Qwen3 head over 15 levels of the AI share; a window's margin is the log-odds of the expected
  share, a text's score the sigmoid of its windows' mean margin;
- the strict verdict on that whole-text score (its "Strict setting, applied to each text as a
  whole"), not the service's per-sentence segment verdict.

`score` is the expected share of AI-written text, so it is `amount` too. A text that cleaning
empties has no windows: it scores `EMPTY`, human."""

import numpy as np
import polars as pl
import torch

from aidbench.classifier import Classifier, ClassifierMeta
from aidbench.detectors.paratrace.prep import prepare

STRIDE = 128  # tokens shared by consecutive windows
EMPTY = 0.0  # the score of a text with no tokens


class Paratrace(Classifier):
    def meta(self) -> ClassifierMeta:
        return ClassifierMeta(
            variant="v10",
            version=1,
            repo="empirischtech/paratrace-v10",
            revision="c91e6536285ca3a7cec4b674425ea5167daed46e",
            reference="https://huggingface.co/empirischtech/paratrace-v10",
            license="CC-BY-NC-SA-4.0",
            batch_size=16,  # texts per predict, and windows per forward pass: its default
            mixed=False,
            ai_index=-1,  # level 14, fully AI
            temperature=1.0,
            dtype="bfloat16",  # detector.py's choice on Ampere and later; its dev evals ran in it
            autocast=None,
            max_length=512,  # window size
            cut=0.1698,  # `OPERATING_POINTS["strict"]`: flags 1% of its held-out dev human texts
        )

    def clean(self, text: str) -> str:
        return prepare(text)

    def margins(self, windows: list[list[int]]) -> np.ndarray:
        """Each window's log-odds of its expected AI share."""
        size, pad = self.meta().max_length, self.tokenizer.pad_token_id
        # a lone window gets an all-padding companion, dropped after
        ids = torch.full((max(len(windows), 2), size), pad)
        mask = torch.zeros_like(ids)
        for r, window in enumerate(windows):
            ids[r, : len(window)] = torch.tensor(window, dtype=torch.long)
            mask[r, : len(window)] = 1
        with torch.inference_mode():
            out = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device))
        logits = out.logits.float()[: len(windows)]
        levels = torch.linspace(0.0, 1.0, logits.shape[-1], device=logits.device)
        expected = (logits.softmax(dim=-1) @ levels).clamp(1e-6, 1 - 1e-6)
        margin = (torch.log(expected) - torch.log1p(-expected)).double().cpu().numpy()
        if not np.isfinite(margin).all():
            raise FloatingPointError(f"{self.name()}: a non-finite window score")
        return margin

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        meta = self.meta()
        windows, owner = [], []
        for j, text in enumerate(rows["text"]):
            ids = self.tokenizer(self.clean(text), add_special_tokens=False, verbose=False)
            ids = ids["input_ids"]
            for start in range(0, len(ids), meta.max_length - STRIDE):
                stop = min(start + meta.max_length, len(ids))
                windows.append(ids[start:stop])
                owner.append(j)
                if stop == len(ids):
                    break
        step = meta.batch_size
        chunks = [self.margins(windows[s : s + step]) for s in range(0, len(windows), step)]
        margin = np.concatenate([np.empty(0), *chunks])
        counts = np.bincount(owner, minlength=len(rows))
        sums = np.bincount(owner, weights=margin, minlength=len(rows))
        score = 1 / (1 + np.exp(-sums / np.maximum(counts, 1)))
        score[counts == 0] = EMPTY
        ai = pl.col("score") >= meta.cut  # its `>=`
        return pl.DataFrame({"score": score}).with_columns(
            verdict=pl.when(ai).then(pl.lit("ai")).otherwise(pl.lit("human")),
            amount="score",
        )
