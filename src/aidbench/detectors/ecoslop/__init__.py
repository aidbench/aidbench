"""EcoSlop-9B (EcoGPT, formerly DualDet-v3-9B) as `score_texts` of its `detector.py`, in bf16."""

from datetime import date

import polars as pl
import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from aidbench.detector import Desc, Detector, Link


class EcoslopDesc(Desc, frozen=True):
    repo: str
    revision: str
    base: str  # the backbone under its LoRA, not in its repo
    base_revision: str
    max_length: int  # tokens with EOS; longer texts are truncated


class Ecoslop(Detector[tuple[torch.Tensor, torch.Tensor]]):
    def desc(self) -> EcoslopDesc:
        return EcoslopDesc(
            variant="9b",
            version=1,
            name="EcoSlop-9B",
            size="9B",
            repo="ecogpt/dualdet-v3-9b",
            revision="8b159ed51bb06c37aebb0c86d08b913002cbfecf",
            base="Qwen/Qwen3.5-9B-Base",
            base_revision="68c46c4b3498877f3ef123c856ecfde50c39f404",
            released=date(2026, 12, 19),  # as dualdet_v3.safetensors, renamed on the 23rd
            links=[
                Link(
                    kind="paper",
                    url="https://doi.org/10.5281/zenodo.25583100",
                    title="Palmer, Zenodo 2026",
                ),
                Link(kind="code", url="https://github.com/kbdevs/research"),
                Link(kind="demo", url="https://huggingface.co/spaces/ecogpt/dualdet-v3-9b"),
            ],
            license="EcoGPT-Attribution-1.0",
            batch_size=16,  # its `MAX_BATCH_TEXTS`
            mixed=True,
            max_length=1536,
        )

    def load(self, device: torch.device) -> None:
        from aidbench.detectors.ecoslop.model import EcoslopModel  # it imports peft

        desc = self.desc()
        cfg = EcoslopModel.config(desc.repo, desc.revision, "meta.json")
        if (cfg["base_model"], cfg["max_len"]) != (desc.base, desc.max_length):
            raise ValueError(f"{desc.repo}: on {cfg['base_model']}, {cfg['max_len']} tokens")
        self.eos = cfg["eos_token_id"]
        # Platt scaling of the gz5 and pg41 logits: P(human) is sigmoid(a * logit + b)
        platt = [cfg["platt_gz5"], cfg["platt_pg41"]]
        self.a = torch.tensor([p["a"] for p in platt], dtype=torch.float64, device=device)
        self.b = torch.tensor([p["b"] for p in platt], dtype=torch.float64, device=device)
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            desc.base, revision=desc.base_revision
        )
        self.model = EcoslopModel.load(
            desc.repo, desc.revision, desc.base, desc.base_revision, device
        )

    def prepare(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """The ids, padded with EOS to a multiple of 16 tokens as it pads, and their lengths."""
        desc = self.desc()
        enc = self.tokenizer(
            [t.strip() or "empty" for t in texts], add_special_tokens=False, verbose=False
        )
        ids = [[*row[: desc.max_length - 1], self.eos] for row in enc["input_ids"]]
        lengths = torch.tensor([len(row) for row in ids])
        batch = torch.full((len(ids), 16 * -(-int(lengths.max()) // 16)), self.eos)
        for j, row in enumerate(ids):
            batch[j, : len(row)] = torch.tensor(row, dtype=torch.long)
        return batch, lengths

    def predict(self, batch: tuple[torch.Tensor, torch.Tensor]) -> pl.DataFrame:
        """`score` is its `p_ai`, 1 - the lower of its two P(human); the verdict is its `label`."""
        with torch.inference_mode():
            logits = self.model(*batch).double()
        human = pl.col("human")
        p_human = torch.sigmoid(self.a * logits + self.b).amin(dim=1).cpu().numpy()
        return pl.DataFrame({"human": p_human}).select(
            score=1 - human,
            verdict=pl.when(human >= 0.70)  # `HUMAN_THRESHOLD` and `AI_THRESHOLD` of its code
            .then(pl.lit("human"))
            .when(human <= 0.35)
            .then(pl.lit("ai"))
            .otherwise(pl.lit("mixed")),
        )
