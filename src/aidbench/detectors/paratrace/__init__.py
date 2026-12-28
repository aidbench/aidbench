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

from datetime import date

import numpy as np
import polars as pl
import torch

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link
from aidbench.detectors.paratrace.prep import prepare

STRIDE = 128  # tokens shared by consecutive windows
EMPTY = 0.0  # the score of a text with no tokens


class Paratrace(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="v10",
            version=1,
            name="ParaTrace v10",
            size="4B",
            repo="empirischtech/paratrace-v10",
            revision="c91e6536285ca3a7cec4b674425ea5167daed46e",
            base="Qwen/Qwen3-4B-Base",
            released=date(2026, 11, 17),
            links=[
                Link(kind="report", url="https://paratrace.net/benchmarks"),
                Link(kind="demo", url="https://paratrace.net/"),
            ],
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

    def prepare(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Every window of the texts padded to `max_length`, and the windows of each text."""
        size, pad = self.desc().max_length, self.tokenizer.pad_token_id
        windows, counts = [], []
        for text in texts:
            ids = self.tokenizer(self.clean(text), add_special_tokens=False, verbose=False)
            ids = ids["input_ids"]
            counts.append(0)
            for start in range(0, len(ids), size - STRIDE):
                stop = min(start + size, len(ids))
                windows.append(ids[start:stop])
                counts[-1] += 1
                if stop == len(ids):
                    break
        ids = torch.full((len(windows), size), pad)
        mask = torch.zeros_like(ids)
        for r, window in enumerate(windows):
            ids[r, : len(window)] = torch.tensor(window, dtype=torch.long)
            mask[r, : len(window)] = 1
        return {"input_ids": ids, "attention_mask": mask, "windows": torch.tensor(counts)}

    def margins(self, ids: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
        """Each window's log-odds of its expected AI share."""
        windows = len(ids)
        if windows == 1:  # a lone window gets an all-padding companion, dropped after
            ids = torch.cat([ids, torch.full_like(ids, self.tokenizer.pad_token_id)])
            mask = torch.cat([mask, torch.zeros_like(mask)])
        with torch.inference_mode():
            out = self.model(input_ids=ids, attention_mask=mask)
        logits = out.logits.float()[:windows]
        levels = torch.linspace(0.0, 1.0, logits.shape[-1], device=logits.device)
        expected = (logits.softmax(dim=-1) @ levels).clamp(1e-6, 1 - 1e-6)
        margin = (torch.log(expected) - torch.log1p(-expected)).double().cpu().numpy()
        if not np.isfinite(margin).all():
            raise FloatingPointError(f"{self.name()}: a non-finite window score")
        return margin

    def predict(self, batch: dict[str, torch.Tensor]) -> pl.DataFrame:
        desc = self.desc()
        ids, mask, step = batch["input_ids"], batch["attention_mask"], desc.batch_size
        chunks = [
            self.margins(ids[s : s + step], mask[s : s + step]) for s in range(0, len(ids), step)
        ]
        margin = np.concatenate([np.empty(0), *chunks])
        counts = batch["windows"].cpu().numpy()
        owner = np.repeat(np.arange(len(counts)), counts)
        sums = np.bincount(owner, weights=margin, minlength=len(counts))
        score = 1 / (1 + np.exp(-sums / np.maximum(counts, 1)))
        score[counts == 0] = EMPTY
        ai = pl.col("score") >= desc.cut  # its `>=`
        return pl.DataFrame({"score": score}).with_columns(verdict=self.binary(ai), amount="score")
