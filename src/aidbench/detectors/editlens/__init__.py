"""The EditLens models (Pangram, ICLR 2026), as `scripts/inference.py` of their repo runs them: the
`clean_text` of `scripts/preprocess.py`, bf16 autocast, the expected bucket of AI editing as the
score and the amount. The authors ship no verdict."""

import re
from datetime import date

import numpy as np
import polars as pl
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link

BOILERPLATE = ("Sure", "Here", "Abstract", "Title", "I'm happy to help", "Certainly")
BUCKETS = 4  # of both heads: 0 is human, the last one AI
LINKS = [  # of both models
    Link(kind="paper", url="https://arxiv.org/abs/2510.03154", title="Thai et al., ICLR 2026"),
    Link(kind="blog", url="https://www.pangram.com/blog/introducing-open-pangram"),
    Link(kind="code", url="https://github.com/pangramlabs/EditLens"),
]


class EditLens(Classifier):
    def clean(self, text: str) -> str:
        import emoji  # here, not in `load`: the two variants load apart

        text = emoji.demojize(text)
        if "</think>" in text:
            text = text.split("</think>")[1].strip()
        paragraphs = [p for p in text.split("\n") if p.strip()]
        if len(paragraphs) > 1:  # a chat model's opening line is dropped
            first = emoji.replace_emoji(re.sub(r"^[^a-zA-Z0-9]*", "", paragraphs[0]), "")
            if first.startswith(BOILERPLATE):
                text = "\n".join(paragraphs[1:])
        return re.sub(r"\s+", " ", text.lower()).strip()

    def score(self, logits: np.ndarray) -> np.ndarray:
        """The expected bucket, from 0 (human) to 1 (AI)."""
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True) @ np.arange(BUCKETS) / (BUCKETS - 1)

    def predict(self, batch: dict[str, torch.Tensor]) -> pl.DataFrame:
        return super().predict(batch).with_columns(amount="score")


class EditLensRoberta(EditLens):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="roberta-large",
            version=1,
            name="EditLens RoBERTa-large",
            size="355M",
            repo="pangram/editlens_roberta-large",
            revision="f93e1ace74528cfb48f337ab2fe946fb71a728cb",
            base="FacebookAI/roberta-large",
            released=date(2026, 3, 17),
            links=LINKS,
            license="CC-BY-NC-SA-4.0",
            batch_size=64,
            mixed=False,
            ai_index=-1,
            temperature=1.0,
            dtype="float32",
            autocast="bfloat16",
            max_length=512,
            cut=None,
        )


class AdapterDesc(ClassifierDesc, frozen=True):
    base: str  # the model the adapter is on
    base_revision: str


class NormedLinear(nn.Module):
    """The head `scripts/train.py` puts on a causal LM: LayerNorm, then a linear layer."""

    def __init__(self, hidden: int, buckets: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.linear = nn.Linear(hidden, buckets, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm(x))


class EditLensLlama(EditLens):
    """The QLoRA adapter on Llama-3.2-3B: the base in 4-bit, the adapter with its head on top."""

    def desc(self) -> AdapterDesc:
        return AdapterDesc(
            variant="llama-3.2-3b",
            version=1,
            name="EditLens Llama-3.2-3B",
            size="3B",
            repo="pangram/editlens_Llama-3.2-3B",
            revision="b4a297be1d4c36a2a02c7709ae12f3c6626fae58",
            base="meta-llama/Llama-3.2-3B",
            base_revision="13afe5124825b4f3751f836b40dafda64c1ed062",
            released=date(2026, 3, 17),
            links=LINKS,
            license="CC-BY-NC-SA-4.0",
            batch_size=32,
            mixed=False,
            ai_index=-1,
            temperature=1.0,
            dtype="bfloat16",
            autocast="bfloat16",
            max_length=1024,
            cut=None,
        )

    def load(self, device: torch.device) -> None:
        from peft import PeftModel

        desc = self.desc()
        self.tokenizer = AutoTokenizer.from_pretrained(desc.repo, revision=desc.revision)  # ty: ignore[invalid-assignment]
        self.tokenizer.padding_side = "left"  # the head reads the last token
        model = AutoModelForSequenceClassification.from_pretrained(
            desc.base,
            revision=desc.base_revision,
            num_labels=BUCKETS,
            dtype=getattr(torch, desc.dtype),
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            ),
            device_map={"": device},
        )
        model.config.pad_token_id = self.tokenizer.pad_token_id
        model.score = NormedLinear(model.config.hidden_size, BUCKETS).to(device)
        self.model = PeftModel.from_pretrained(model, desc.repo, revision=desc.revision).eval()
