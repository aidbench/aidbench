"""Authentic v1's model, a PyTorch port of the `Detector` of its `model/train.py` (MLX, the only
runtime its repo ships), with `surprisal=True` as its run was trained:
- Qwen3.5-2B-Base in bf16, LoRA on every projection of its last 16 layers (mlx_lm's `LoRALinear`:
  the base output plus `scale` times `(x @ lora_a) @ lora_b`, computed in fp32, cast back);
- the first layers, which have no LoRA, run once (`trunk`); the rest run twice: with LoRA for the
  heads, without it for the base model's surprisal and entropy of each next token
  (`surprisal_features`), whose mean and spread per text feed the document head;
- the document head: attention pooling of the final states in fp32, the six statistics through
  `s_doc`, then P(AI) and involvement logits. The token head is not run."""

import json

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
)

LM = "lm.language_model.model."  # the backbone's keys in its weights
BASE = "model.language_model."  # the text tower's keys in the base checkpoint
DOC_STATS = 6  # per text: mean and spread of surprisal, entropy and their difference
FEATURE_SCALE = 5.0  # nats; brings typical values near 1
FEATURE_CHUNK = 4  # rows per base-model pass: full-vocabulary logits are large


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, a: torch.Tensor, b: torch.Tensor, scale: float) -> None:
        super().__init__()
        self.linear = linear
        self.lora_a = nn.Parameter(a, requires_grad=False)  # (in, rank), fp32
        self.lora_b = nn.Parameter(b, requires_grad=False)  # (rank, out), fp32
        self.scale = scale
        self.on = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        if not self.on:
            return y  # its `base_model` sets the scale to 0: y + 0
        z = (x.float() @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).to(x.dtype)


class AuthenticModel(nn.Module):
    def __init__(self, body: Qwen3_5TextModel, hidden: int, invest: int) -> None:
        super().__init__()
        self.body = body
        self.attn = nn.Linear(hidden, 1)
        self.s_doc = nn.Linear(DOC_STATS, 32)
        self.doc = nn.Linear(hidden + 32, 1 + invest)
        self.first = len(body.layers)  # the first layer with LoRA

    @staticmethod
    def load(
        repo: str, revision: str, base: str, base_revision: str, scale: float, device: torch.device
    ) -> AuthenticModel:
        config = json.loads(
            open(hf_hub_download(base, "config.json", revision=base_revision)).read()
        )
        index = json.loads(
            open(
                hf_hub_download(base, "model.safetensors.index.json", revision=base_revision)
            ).read()
        )
        state = {}
        for shard in sorted(set(index["weight_map"].values())):
            part = load_file(
                hf_hub_download(base, shard, revision=base_revision), device=str(device)
            )
            state |= {k.removeprefix(BASE): v for k, v in part.items() if k.startswith(BASE)}
        with torch.device("meta"):
            body = Qwen3_5TextModel(Qwen3_5TextConfig(**config["text_config"]))
        body.load_state_dict(state, strict=True, assign=True)
        # the rotary frequencies are a buffer the checkpoint does not hold
        body.rotary_emb = Qwen3_5TextRotaryEmbedding(body.config).to(device)
        weights = load_file(hf_hub_download(repo, "weights.safetensors", revision=revision))
        lora = {k.removeprefix(LM): v for k, v in weights.items() if k.startswith(LM)}
        for key in sorted(k for k in lora if k.endswith(".lora_a")):
            path = key.removesuffix(".lora_a")
            parent, name = path.rsplit(".", 1)
            owner = body.get_submodule(parent)
            linear = getattr(owner, name)
            a, b = lora.pop(key).to(device), lora.pop(f"{path}.lora_b").to(device)
            setattr(owner, name, LoRALinear(linear, a, b, scale))
        if lora:
            raise ValueError(f"{repo}: unmatched LoRA weights {sorted(lora)[:4]}")
        hidden = body.config.hidden_size
        model = AuthenticModel(body, hidden, weights["doc.weight"].shape[0] - 1)
        heads = {
            "attn.weight": weights["attn.weight"],
            "attn.bias": weights["attn.bias"],
            "s_doc.weight": weights["s_doc.layers.0.weight"],
            "s_doc.bias": weights["s_doc.layers.0.bias"],
            "doc.weight": weights["doc.weight"],
            "doc.bias": weights["doc.bias"],
        }
        for name in heads:
            module, param = name.split(".")
            setattr(getattr(model, module), param, nn.Parameter(heads[name].float().to(device)))
        model.first = min(
            i
            for i, layer in enumerate(body.layers)
            if any(isinstance(m, LoRALinear) for m in layer.modules())
        )
        return model.eval()

    def run(self, layers: list[nn.Module], h: torch.Tensor) -> torch.Tensor:
        """Decoder layers with no mask, so the full-attention ones are causal; right padding is
        never seen by a real position."""
        b, length = h.shape[:2]
        pos = torch.arange(length, device=h.device).view(1, 1, -1).expand(4, b, -1)
        cos_sin = self.body.rotary_emb(h, pos[1:])
        for layer in layers:
            h = layer(h, position_embeddings=cos_sin, position_ids=pos[0])
        return h

    def lora(self, on: bool) -> None:
        for m in self.body.modules():
            if isinstance(m, LoRALinear):
                m.on = on

    def surprisal(self, h0: torch.Tensor, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        """Per text (B, 6): the mean and spread of next-token surprisal, entropy and their
        difference under the base model, over tokens 1 to n - 1, in units of `FEATURE_SCALE`.
        Logits stay in bf16; the log-sum-exp and the entropy's sum are in fp32."""
        top = list(self.body.layers[self.first :])
        embed = self.body.embed_tokens.weight
        rows = []
        self.lora(False)
        try:
            for i in range(0, len(x), FEATURE_CHUNK):
                xi = x[i : i + FEATURE_CHUNK]
                h = self.body.norm(self.run(top, h0[i : i + FEATURE_CHUNK]))
                logits = (h @ embed.T)[:, :-1]  # tied: the embeddings as the LM head
                lse = torch.logsumexp(logits.float(), dim=-1)
                target = logits.gather(-1, xi[:, 1:, None]).squeeze(-1)
                p = torch.softmax(logits.float(), dim=-1).to(logits.dtype)
                ent = lse - (p * logits).float().sum(-1)
                pair = torch.stack([lse - target.float(), ent], dim=-1)
                rows.append(F.pad(pair, (0, 0, 1, 0)))
                del logits, lse, target, p, ent
        finally:
            self.lora(True)
        pair = torch.cat(rows) / FEATURE_SCALE
        pos = torch.arange(x.shape[1], device=x.device)[None]
        valid = ((pos < n[:, None]) & (pos > 0)).float()
        s, e = pair[..., 0] * valid, pair[..., 1] * valid
        count = valid.sum(1).clamp(min=1)

        def mean_std(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m = (v * valid).sum(1) / count
            return m, (((v - m[:, None]) ** 2 * valid).sum(1) / count).sqrt()

        return torch.stack([t for v in (s, e, s - e) for t in mean_std(v)], dim=-1)

    def forward(self, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        """Document logits (B, 1 + involvement outputs) of right-padded windows of `n` tokens."""
        h0 = self.run(list(self.body.layers[: self.first]), self.body.embed_tokens(x))
        stats = self.surprisal(h0, x, n)
        h = self.body.norm(self.run(list(self.body.layers[self.first :]), h0)).float()
        valid = torch.arange(x.shape[1], device=x.device)[None] < n[:, None]
        w = self.attn(h).squeeze(-1).masked_fill(~valid, -torch.inf)
        pooled = (torch.softmax(w, dim=-1)[..., None] * h).sum(1)
        pooled = torch.cat([pooled, F.gelu(self.s_doc(stats))], dim=-1)
        return self.doc(pooled)
