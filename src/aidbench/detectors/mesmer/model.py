"""Mesmer's document model: a Qwen3.5 text tower and its document head on the last token's state.

The int8 weights are per-row int8 with a scale, dequantized to bf16 once at load; its own `Linear`
does the same per call."""

import json

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
)


class DocHead(nn.Module):
    def __init__(self, hidden: int, classes: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.linear = nn.Linear(hidden, classes, bias=False)


class MesmerModel(nn.Module):
    """The backbone and `head.*` of its checkpoint; `seg.*`, the sentence head, is dropped."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.text = Qwen3_5TextModel(Qwen3_5TextConfig(**cfg["text"]))  # sdpa, its choice
        self.head = DocHead(cfg["text"]["hidden_size"], cfg["detector"]["n_classes"])

    @staticmethod
    def config(repo: str, revision: str, name: str) -> dict:
        """One of the repo's JSON files: `config.json`, `policy.json`."""
        return json.loads(open(hf_hub_download(repo, name, revision=revision)).read())

    @staticmethod
    def load(repo: str, revision: str, int8: bool, device: torch.device) -> MesmerModel:
        cfg = MesmerModel.config(repo, revision, "config.json")
        file = "int8/model.safetensors" if int8 else "model.safetensors"
        weights = load_file(hf_hub_download(repo, file, revision=revision), device=str(device))
        for key in [k for k in weights if k.endswith(".weight_scale")]:
            scale = weights.pop(key).float()
            name = key.removesuffix("_scale")
            weights[name] = (weights[name].float() * scale[:, None]).to(torch.bfloat16)
        state = {}
        for k, v in weights.items():
            if k.startswith("head."):
                state[k] = v.float()  # its loader casts the head to fp32
            elif not k.startswith("seg."):
                state["text." + k] = v
        with torch.device("meta"):  # 9B in fp32 would not fit
            model = MesmerModel(cfg)
        model.load_state_dict(state, strict=True, assign=True)
        # the rotary frequencies are a buffer the checkpoint does not hold
        model.text.rotary_emb = Qwen3_5TextRotaryEmbedding(model.text.config).to(device)
        return model.eval()

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Logits (batch, 3) at each text's last token, with no attention mask: every layer is
        causal and the padding is on the right."""
        with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16):
            hs = self.text(input_ids=ids, use_cache=False).last_hidden_state
        pooled = hs[torch.arange(len(ids), device=ids.device), lengths - 1]
        with torch.autocast(device_type=ids.device.type, enabled=False):
            return self.head.linear(self.head.norm(pooled.float()))
