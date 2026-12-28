"""Spotext 4B (White Circle Halo competition) as `evaluate_model` of its `spotext_eval.py` scores a
text, the path of its card's numbers:
- the raw text's ids without special tokens, every one, in windows of 512 every 256, the last
  ending with the text;
- each window twice in one sequence (Repeat2), right-padded with a mask, through its Qwen3-4B in
  bf16; the second copy's layer-27 and layer-36 states are read;
- a token's states averaged over the windows that cover it, in bf16 as it keeps them;
- its locked probe on those states and its token head, blended (Ramp-128) as `prep.py` does.

`score` is that blend, P(AI) + P(AI-assisted) / 2 of the probe for any text of 128 tokens or more;
ai at `cut` or above (its `>=`), else human. No `amount`: no code of its defines the card's AI
share. A text with no tokens scores `EMPTY`, as in its code."""

from datetime import date

import numpy as np
import polars as pl
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForTokenClassification, AutoTokenizer, PreTrainedTokenizerBase

from aidbench.detector import Desc, Detector, Link
from aidbench.detectors.spotext.prep import (
    STRIDE,
    WIN,
    document_score,
    running_mean,
    scoring_windows,
)

PROBE = "l27l36-tok-3cls-probe-v8m-l23000.pt"
LAYER = 26  # the layer whose output is the probe's layer-27 state
WINDOWS = 32  # windows per forward pass, its default batch
EMPTY = 0.0  # the score of a text with no tokens


class SpotextDesc(Desc, frozen=True):
    repo: str
    revision: str
    cut: float  # a score at or above it says ai


# the forward passes of the texts' windows (ids twice, mask), each window's (text, start,
# tokens), and each text's tokens
type Batch = tuple[list[tuple[torch.Tensor, torch.Tensor]], np.ndarray, list[int]]


class Spotext(Detector[Batch]):
    def desc(self) -> SpotextDesc:
        return SpotextDesc(
            variant="4b",
            version=1,
            name="Spotext 4B",
            size="4B",
            repo="gitcommit90/spotext",
            revision="16532b1deb617d30040ff1bbdea333784a20d77b",
            base="Qwen/Qwen3-4B-Instruct-2507",
            released=date(2026, 12, 13),
            links=[
                Link(
                    kind="report",
                    url="https://huggingface.co/spaces/gitcommit90/spotext/resolve/main/Spotext_4B_Technical_Report.pdf",
                ),
                # the evaluation code this module follows; Public-Bytes/spotext has a README only
                Link(kind="code", url="https://github.com/gitcommit90/halo/tree/work"),
                Link(kind="demo", url="https://spotext.com"),
            ],
            license="Apache-2.0",
            batch_size=8,  # its longest texts' token states overflow 32 GB at 32 rows
            mixed=False,
            cut=0.5025,  # its THRESHOLD
        )

    def load(self, device: torch.device) -> None:
        desc = self.desc()
        self.device = device
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            desc.repo, revision=desc.revision
        )
        path = hf_hub_download(desc.repo, PROBE, revision=desc.revision)
        # tensors only; its own loader unpickles with weights_only=False
        probe = torch.load(path, map_location="cpu", weights_only=True)
        self.probe = {k: probe[k].float().to(device) for k in ("mu", "sd", "W", "b")}
        model = AutoModelForTokenClassification.from_pretrained(
            desc.repo, revision=desc.revision, dtype=torch.bfloat16
        )
        model.to(device).eval()
        self.backbone = model.model
        self.w_head = model.score.weight.detach().float()
        self.b_head = model.score.bias.detach().float()
        pad = model.config.pad_token_id
        self.pad = pad if pad is not None else self.tokenizer.eos_token_id
        self.hidden = model.config.hidden_size
        self.captured: list[torch.Tensor] = []

        def capture(_module: torch.nn.Module, _inputs: tuple, out: torch.Tensor | tuple) -> None:
            self.captured[:] = [out[0] if isinstance(out, tuple) else out]

        self.backbone.layers[LAYER].register_forward_hook(capture)

    def prepare(self, texts: list[str]) -> Batch:
        ids = [
            self.tokenizer(t, add_special_tokens=False, verbose=False)["input_ids"] for t in texts
        ]
        jobs = [
            (j, start, row[start:stop])
            for j, row in enumerate(ids)
            for start, stop in scoring_windows(len(row), WIN, STRIDE)
        ]
        jobs.sort(key=lambda job: len(job[2]))  # its order: a text's windows stay in order
        passes = []
        for first in range(0, len(jobs), WINDOWS):
            batch = jobs[first : first + WINDOWS]
            width = max(len(w) for _, _, w in batch)
            tokens = torch.full((len(batch), 2 * width), self.pad, dtype=torch.long)
            mask = torch.zeros_like(tokens)
            for k, (_, _, w) in enumerate(batch):
                tokens[k, : 2 * len(w)] = torch.tensor(w + w, dtype=torch.long)
                mask[k, : 2 * len(w)] = 1
            passes.append((tokens, mask))
        spans = np.asarray([(j, start, len(w)) for j, start, w in jobs], np.int64).reshape(-1, 3)
        return passes, spans, [len(row) for row in ids]

    def predict(self, batch: Batch) -> pl.DataFrame:
        passes, spans, lengths = batch
        states = [
            torch.zeros(n, 2, self.hidden, dtype=torch.bfloat16, device=self.device)
            for n in lengths
        ]
        counts = [torch.zeros(n, dtype=torch.int16, device=self.device) for n in lengths]
        window = iter(spans.tolist())
        for tokens, mask in passes:
            with torch.inference_mode():
                out = self.backbone(input_ids=tokens, attention_mask=mask)
                sel = torch.stack([self.captured[0], out.last_hidden_state], dim=2)
                for k in range(len(tokens)):
                    j, start, n = next(window)
                    span = slice(start, start + n)
                    running_mean(states[j][span], counts[j][span], sel[k, n : 2 * n])
        score = []
        with torch.inference_mode():
            for h in states:
                if len(h) == 0:
                    score.append(EMPTY)
                    continue
                score.append(document_score(h.float(), self.w_head, self.b_head, self.probe))
        ai = pl.col("score") >= self.desc().cut
        return pl.DataFrame({"score": score}, schema={"score": pl.Float64}).with_columns(
            verdict=self.binary(ai)
        )
