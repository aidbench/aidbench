"""Ouroboros v7 (Jourdelune), an open reimplementation of Pangram 4, as `Predictor.predict` of its
package labels a text, the path its `run_eval` scores:
- the raw text's ids without special tokens, every one, in windows of `window_tokens` every
  `stride_tokens`, the last ending with the text;
- each window twice in one sequence (Repeat2), right-padded with a mask, through its merged
  Qwen3-1.7B under bf16 autocast: 15 buckets of the window's AI share and a mixed-authorship
  probability at the last position, Human / AI-assisted / AI-generated logits on the second copy;
- per token, the windows' logits and bucket priors averaged, the mixed log-odds centre-weighted;
- its fitted calibrator, the Potts CRF, a sentence vote and runs merged below
  `min_segment_tokens` (`prep.py`), then the character share of each class.

`score` and `amount` are its weighted AI fraction, the AI-generated share plus half the
AI-assisted share, the scalar its `run_eval` ranks texts by. Its verdict is its document label:
human at a human share of `human_fraction_threshold` or more, ai at an AI-generated share of
`ai_fraction_threshold` or more, else mixed. Its humanizer head is not read. A text with no
tokens decodes as in its code: one human segment, so score 0, and mixed when the text is empty
(its fractions are then all 0)."""

import json
from datetime import date

import numpy as np
import polars as pl
import torch
import yaml
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from aidbench.detector import Desc, Detector, Link
from aidbench.detectors.ouroboros.model import OuroborosModel
from aidbench.detectors.ouroboros.prep import aggregate, postprocess, window_bounds

WINDOWS = 16  # windows per forward pass


class OuroborosDesc(Desc, frozen=True):
    repo: str
    revision: str
    window: int  # tokens of a window
    stride: int  # tokens between window starts


# the forward passes of the texts' windows (ids, mask, lengths), each window's (text, lo, hi),
# the texts and their tokens' character spans
type Batch = tuple[
    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], np.ndarray, list[str], list[np.ndarray]
]


class Ouroboros(Detector[Batch]):
    def desc(self) -> OuroborosDesc:
        return OuroborosDesc(
            variant="1.7b",
            version=1,
            name="Ouroboros v7",
            size="1.7B",
            repo="Jour/ouroboros-detector",
            revision="04e03a11d40d4d330a66162158f42ce217c5f4ce",
            base="Qwen/Qwen3-1.7B-Base",
            released=date(2026, 10, 2),
            links=[
                Link(kind="code", url="https://github.com/Jourdelune/ouroboros-detector"),
                Link(kind="demo", url="https://huggingface.co/spaces/Jour/ouroboros"),
            ],
            license="Apache-2.0",
            batch_size=16,
            mixed=True,
            window=512,
            stride=256,
        )

    def load(self, device: torch.device) -> None:
        desc = self.desc()
        cfg = yaml.safe_load(
            open(hf_hub_download(desc.repo, "ouroboros_config.yaml", revision=desc.revision))
        )
        if (cfg["data"]["window_tokens"], cfg["data"]["stride_tokens"]) != (
            desc.window,
            desc.stride,
        ):
            raise ValueError(f"{desc.repo}: its windows are {cfg['data']}")
        self.post = cfg["postprocess"]
        path = hf_hub_download(desc.repo, "calibrator.json", revision=desc.revision)
        self.calibrator = json.loads(open(path).read())
        if self.calibrator["identity"]:
            raise ValueError(f"{desc.repo}: its identity calibrator is not built")
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            desc.repo, revision=desc.revision
        )
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.tokenizer.eos_token_id  # its `load_tokenizer`
        self.model = OuroborosModel.load(desc.repo, desc.revision, device)

    def prepare(self, texts: list[str]) -> Batch:
        desc = self.desc()
        enc = self.tokenizer(
            texts, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        jobs = [
            (j, lo, hi)
            for j, ids in enumerate(enc["input_ids"])
            if ids
            for lo, hi in window_bounds(len(ids), desc.window, desc.stride)
        ]
        passes = []
        for first in range(0, len(jobs), WINDOWS):
            batch = jobs[first : first + WINDOWS]
            lengths = torch.tensor([hi - lo for _, lo, hi in batch])
            ids = torch.full((len(batch), 2 * int(lengths.max())), self.pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row, (j, lo, hi) in enumerate(batch):
                window = torch.tensor(enc["input_ids"][j][lo:hi], dtype=torch.long)
                n = hi - lo
                ids[row, :n] = window
                ids[row, n : 2 * n] = window
                mask[row, : 2 * n] = 1
            passes.append((ids, mask, lengths))
        spans = [np.asarray(o, np.int64).reshape(-1, 2) for o in enc["offset_mapping"]]
        return passes, np.asarray(jobs, np.int64).reshape(-1, 3), texts, spans

    def predict(self, batch: Batch) -> pl.DataFrame:
        passes, jobs, texts, spans = batch
        windows: list[list] = [[] for _ in texts]
        job = iter(jobs.tolist())
        for ids, mask, lengths in passes:
            with torch.inference_mode():
                segment, mixed, token = self.model(ids, mask, lengths)
            seg = torch.softmax(segment.float(), -1).cpu().numpy()
            mix = torch.softmax(mixed.float(), -1)[:, 1].cpu().numpy()
            tok = token.float().cpu().numpy()
            for row in range(len(ids)):
                j, lo, hi = next(job)
                windows[j].append((lo, hi, seg[row], tok[row, : hi - lo], float(mix[row])))
        score, verdict = np.zeros(len(texts)), []
        for j, text in enumerate(texts):
            offsets = [tuple(o) for o in spans[j].tolist()]
            features, mixed_logodds = aggregate(len(offsets), windows[j])
            f_ai, label = postprocess(
                features, mixed_logodds, offsets, text, self.calibrator, self.post
            )
            score[j] = f_ai
            verdict.append(label)
        return pl.DataFrame({"score": score, "verdict": verdict}).with_columns(amount="score")
