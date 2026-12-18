"""VibeFlow AI Slop's model, the `Student` of its `pytorch/modeling.py` without the family and genre
heads: the Qwen3.5-4B-Base text tower its repo ships in `pytorch/backbone`, LoRA adapters on every
projection, and a head on the last token's state: Human, AI, AI-assisted."""

import json

import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_file
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
)

BACKBONE = "pytorch/backbone"
PREFIX = "model.language_model."  # the text tower's keys in the backbone's checkpoint


class Head(nn.Module):
    def __init__(self, width: int, classes: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, classes, bias=False)


class VibeflowModel(nn.Module):
    def __init__(self, body: Qwen3_5TextModel, classes: int) -> None:
        super().__init__()
        self.body = body
        self.head = Head(body.config.hidden_size, classes)

    @staticmethod
    def config(repo: str, revision: str, name: str) -> dict:
        """One of the repo's JSON files: `pytorch/config.json`, `pytorch/policy.json`."""
        return json.loads(open(hf_hub_download(repo, name, revision=revision)).read())

    @staticmethod
    def load(repo: str, revision: str, weights: str, device: torch.device) -> VibeflowModel:
        """The backbone in bf16, its adapters in fp32 with no input cast and the head in fp32, as
        `load_student` builds them; `weights` (`average`) holds the adapters and the head."""
        cfg = VibeflowModel.config(repo, revision, "pytorch/config.json")
        backbone = VibeflowModel.config(repo, revision, f"{BACKBONE}/config.json")
        index = VibeflowModel.config(repo, revision, f"{BACKBONE}/model.safetensors.index.json")
        state = {}
        for shard in sorted(set(index["weight_map"].values())):
            path = hf_hub_download(repo, f"{BACKBONE}/{shard}", revision=revision)
            part = load_file(path, device=str(device))
            state |= {k.removeprefix(PREFIX): v for k, v in part.items() if k.startswith(PREFIX)}
        with torch.device("meta"):
            body = Qwen3_5TextModel(Qwen3_5TextConfig(**backbone["text_config"]))
        body.load_state_dict(state, strict=True, assign=True)
        # the rotary frequencies are a buffer the checkpoint does not hold
        body.rotary_emb = Qwen3_5TextRotaryEmbedding(body.config).to(device)
        body.requires_grad_(False)
        lora = LoraConfig(
            r=cfg["rank"],
            lora_alpha=cfg["alpha"],
            lora_dropout=0.0,
            target_modules=cfg["targets"],
            bias="none",
        )
        inject_adapter_in_model(lora, body)  # in place
        for name, p in body.named_parameters():
            p.requires_grad_("lora_" in name)
            if "lora_" in name:
                p.data = p.data.float()
        for m in body.modules():
            if hasattr(m, "cast_input_dtype_enabled"):
                m.cast_input_dtype_enabled = False  # ty: ignore[invalid-assignment]
        model = VibeflowModel(body, len(cfg["labels"])).to(device)
        saved = load_file(
            hf_hub_download(repo, f"pytorch/{weights}.safetensors", revision=revision)
        )
        saved = {k: v for k, v in saved.items() if not k.startswith(("family.", "genre."))}
        own = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if set(own) != set(saved):
            raise ValueError(f"{repo}: weights do not match: {sorted(set(own) ^ set(saved))[:4]}")
        with torch.no_grad():
            for k, v in saved.items():
                own[k].copy_(v)
        return model.eval()

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Logits (batch, 3) at each text's last token, with no attention mask: every layer is
        causal and the padding is on the right."""
        with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16):
            hs = self.body(input_ids=ids, use_cache=False).last_hidden_state
        pooled = hs[torch.arange(len(ids), device=ids.device), lengths - 1].float()
        return self.head.linear(self.head.norm(pooled))
