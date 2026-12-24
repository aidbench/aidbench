"""EcoSlop-9B's model: the Qwen3.5-9B-Base text tower with its LoRA merged, its pool and heads."""

import json

import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, LoraModel
from safetensors.torch import load_file
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
)

BASE = "model.language_model."  # the text tower's keys in the base checkpoint


class Pool(nn.Module):
    """Its `MultiScalePool`: attention, mean and last-token pooling of the real tokens, fused."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.attn_proj = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width // 4), nn.Tanh(), nn.Linear(width // 4, 1)
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(3 * width),
            nn.Linear(3 * width, width),
            nn.GELU(),
            nn.Identity(),  # its Dropout(0.0): the checkpoint numbers the layers with it
            nn.LayerNorm(width),
        )

    def forward(self, h: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        real = torch.arange(h.shape[1], device=h.device)[None] < lengths[:, None]
        weights = self.attn_proj(h).squeeze(-1).masked_fill(~real, -1e4).softmax(dim=-1)
        attention = (weights[..., None] * h).sum(dim=1)
        mean = (h * real[..., None]).sum(dim=1) / lengths[:, None]
        last = h[torch.arange(len(h), device=h.device), lengths - 1]
        return self.fuse(torch.cat([attention, mean, last], dim=-1))


class EcoslopModel(nn.Module):
    """The body, `pool` and the two heads its `p_human` reads; `head_origin` is dropped."""

    def __init__(self, body: Qwen3_5TextModel) -> None:
        super().__init__()
        width = body.config.hidden_size
        self.body = body
        self.pool = Pool(width)
        self.head_gz5 = EcoslopModel.head(width)
        self.head_pg41 = EcoslopModel.head(width)

    @staticmethod
    def head(width: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(width, width // 4), nn.GELU(), nn.Identity(), nn.Linear(width // 4, 1)
        )

    @staticmethod
    def config(repo: str, revision: str, name: str) -> dict:
        """One of a repo's JSON files: `meta.json`, `adapter_config.json`, the base's config."""
        return json.loads(open(hf_hub_download(repo, name, revision=revision)).read())

    @staticmethod
    def load(
        repo: str, revision: str, base: str, base_revision: str, device: torch.device
    ) -> EcoslopModel:
        """The base in bf16 with its fp32 LoRA merged in by peft, the pool and heads in fp32."""
        index = EcoslopModel.config(base, base_revision, "model.safetensors.index.json")
        state = {}
        for shard in sorted(set(index["weight_map"].values())):
            path = hf_hub_download(base, shard, revision=base_revision)
            part = load_file(path, device=str(device))  # some of its norms are fp32
            state |= {
                k.removeprefix(BASE): v.to(torch.bfloat16)
                for k, v in part.items()
                if k.startswith(BASE)
            }
        text = EcoslopModel.config(base, base_revision, "config.json")["text_config"]
        with torch.device("meta"):
            body = Qwen3_5TextModel(Qwen3_5TextConfig(**text))
        body.load_state_dict(state, strict=True, assign=True)
        # the rotary frequencies are a buffer the checkpoint does not hold
        body.rotary_emb = Qwen3_5TextRotaryEmbedding(body.config).to(device)
        adapter = EcoslopModel.config(repo, revision, "adapter_config.json")
        lora = LoraConfig(
            r=adapter["r"],
            lora_alpha=adapter["lora_alpha"],
            target_modules=adapter["target_modules"],
        )
        tuner = LoraModel(body, lora, "default", low_cpu_mem_usage=True)
        with torch.device("meta"):  # every weight is assigned below
            model = EcoslopModel(body)
        path = hf_hub_download(repo, adapter["weights_file"], revision=revision)
        saved = {  # its heads are `<head>.net.<layer>`; the LoRA keys are peft's own
            k.replace(".net.", "."): v
            for k, v in load_file(path, device=str(device)).items()
            if not k.startswith("head_origin.")
        }
        # assigned, the LoRA stays fp32: the merge adds its product to the bf16 weight in fp32
        missing, unexpected = model.load_state_dict(saved, strict=False, assign=True)
        if unexpected or any("lora_" in k or not k.startswith("body.") for k in missing):
            raise ValueError(f"{repo}: weights do not match: {[*unexpected, *missing][:4]}")
        tuner.merge_and_unload()  # in place: the body's projections are plain layers again
        return model.eval()

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Logits (batch, 2), gz5 and pg41, with no attention mask: the padding is on the right."""
        with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16):
            h = self.body(input_ids=ids, use_cache=False).last_hidden_state
        with torch.autocast(device_type=ids.device.type, enabled=False):
            pooled = self.pool(h.float(), lengths)
            return torch.cat([self.head_gz5(pooled), self.head_pg41(pooled)], dim=-1)
