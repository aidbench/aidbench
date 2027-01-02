"""Wizard Boxer v3 (Recht): ModernBERT-base over windows, scored as its `standalone/predict.py`."""

from datetime import date

import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link
from aidbench.detectors.wizard_boxer.model import WizardBoxerModel
from aidbench.detectors.wizard_boxer.prep import make_windows, normalize_text


class WizardBoxer(Classifier):
    # trained on PERSUADE and ELLIPSE essays: 14% of task persuade, 22% of learner-ellipse
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="v3",
            version=1,
            name="Wizard Boxer v3",
            size="149M",
            repo="aidbench/wizard-boxer-v3",  # our mirror of the weights of GitHub release v0.3.1
            revision="331e92c0812ab5408a564413d5d4ca9207015f0b",
            base="answerdotai/ModernBERT-base",
            released=date(2026, 12, 10),  # the GitHub release, not the mirror
            links=[Link(kind="code", url="https://github.com/benjamin-recht/wizard-boxer")],
            license="Apache-2.0",
            batch_size=32,  # texts per predict, and windows per forward pass: its default
            mixed=False,
            ai_index=0,  # its one logit
            temperature=1.0,
            dtype="float32",
            autocast="float16",  # on CUDA only, as its code does
            max_length=512,  # of a window
            cut=0.8739058375358582,  # its default threshold, `fpr_0.001` of v3_r1_ft_meta.json
        )

    def load(self, device: torch.device) -> None:
        desc = self.desc()
        self.tokenizer = AutoTokenizer.from_pretrained(desc.repo, revision=desc.revision)  # ty: ignore[invalid-assignment]
        self.model = WizardBoxerModel(desc.repo, desc.revision).to(device).eval()

    def clean(self, text: str) -> str:
        """A window as the model reads it."""
        return normalize_text(text, mask_digits=True, collapse_whitespace=True)

    def prepare(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Every window of the texts, and the windows of each text: none of an empty one."""
        windows, counts = [], []
        for text in texts:
            text = normalize_text(text, collapse_whitespace=True)
            found = [window for _, _, window in make_windows(text)] if text else []
            windows += found
            counts.append(len(found))
        # a batch of empty texts still needs a row for the tokenizer, which `predict` drops
        return {**super().prepare(windows or [""]), "windows": torch.tensor(counts)}

    def predict(self, batch: dict[str, torch.Tensor]) -> pl.DataFrame:
        desc = self.desc()
        ids, mask, step = batch["input_ids"], batch["attention_mask"], desc.batch_size
        autocast = torch.autocast(
            "cuda",
            dtype=getattr(torch, desc.autocast or desc.dtype),
            enabled=ids.device.type == "cuda",
        )
        with torch.inference_mode(), autocast:
            logits = torch.cat(
                [
                    self.model(ids[s : s + step], mask[s : s + step])
                    for s in range(0, len(ids), step)
                ]
            )
        p = logits.float().sigmoid().cpu().numpy()
        counts = batch["windows"].cpu().numpy()
        score = [
            # its `k2` rule: the second highest of three windows or more, else the highest
            float(np.sort(part)[-2 if len(part) >= 3 else -1]) if len(part) else 0.0
            for part in np.split(p[: counts.sum()], np.cumsum(counts)[:-1])
        ]
        ai = pl.col("score") >= desc.cut  # its `>=`
        return pl.DataFrame({"score": score}).with_columns(verdict=self.binary(ai))
