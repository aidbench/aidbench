"""AI Detector 0.8B's model ("Ginger Nut"), a PyTorch port of `detector.py` in
matthewagi/AI-Detector-0.8B (its inference code is Apache-2.0; the repo ships only that MLX
reference and an FP8 runner for SM90 GPUs):
- an encoder (Qwen3.5 layers 0-11) over every position;
- one query per 64 positions, an attention pool of the encoder states;
- a donor attention block, then layers 12-23 over the queries; their full-attention layers read
  the donor's keys and values of the encoder states, each query a window of 512 of them;
- a head on every token of the last copy: Human, Assisted, Generated."""

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextModel,
)

CHUNK = 64  # positions per decoder query
ENCODER = 12  # layers over every position; the rest run over the queries
SPAN = 256  # queries of 4 chunks share a key window ...
BEFORE, AFTER = 128, 384  # ... of the positions this far around its start
ROTARY = 64  # rotated dims of a 256-dim head
THETA = 1e7


def rope(t: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE on the first `ROTARY` dims of `t` (batch, heads, length, dim) at
    `positions` (batch, length), as `mx.fast.rope(traditional=False)`."""
    half = ROTARY // 2
    freq = THETA ** (-torch.arange(0, ROTARY, 2, device=t.device, dtype=torch.float32) / ROTARY)
    theta = positions[:, None, :, None].float() * freq
    cos, sin = theta.cos().to(t.dtype), theta.sin().to(t.dtype)
    a, z, tail = t[..., :half], t[..., half:ROTARY], t[..., ROTARY:]
    return torch.cat([a * cos - z * sin, z * cos + a * sin, tail], dim=-1)


class Donor(nn.Module):
    """The attention block that seeds the queries, as `donor.*` in the checkpoint."""

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen3_5Attention(config, layer_idx=0)  # ty: ignore[invalid-argument-type]


class TokenHead(nn.Module):
    """`gpu/token_head.py`: a token's encoder state plus its query's decoder state."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.token = nn.Linear(width, 128, bias=False)
        self.context = nn.Linear(width, 128, bias=False)
        self.norm = nn.LayerNorm(128)
        self.out = nn.Linear(128, 3)


class Ginger(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.text = Qwen3_5TextModel(config)
        self.pool = nn.Linear(config.hidden_size, 1, bias=False)
        self.donor = Donor(config)
        self.head = TokenHead(config.hidden_size)

    @staticmethod
    def load(repo: str, revision: str, device: torch.device) -> Ginger:
        """Every tensor of `model.safetensors` in its own dtype (two are float32)."""
        model = Ginger(Qwen3_5TextConfig.from_pretrained(repo, revision=revision))
        names = {"attention_pool.score.weight": "pool.weight"}
        weights = {
            names.get(k, k if k.startswith(("donor.", "head.")) else "text." + k): v
            for k, v in load_file(
                hf_hub_download(repo, "model.safetensors", revision=revision)
            ).items()
        }
        model.load_state_dict(weights, strict=True, assign=True)
        return model.to(device).eval()

    def cross(
        self,
        h: torch.Tensor,
        norm: nn.Module,
        attn: Qwen3_5Attention,
        k: torch.Tensor,
        v: torch.Tensor,
        anchors: torch.Tensor,
        visible: torch.Tensor,
    ) -> torch.Tensor:
        """The queries `h` read the encoder's keys and values with `attn`'s q, gate and o."""
        b, c, _ = h.shape
        q, gate = attn.q_proj(norm(h)).view(b, c, -1, 2 * attn.head_dim).chunk(2, dim=-1)
        q = rope(attn.q_norm(q).transpose(1, 2), anchors)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=visible, scale=attn.scaling, enable_gqa=True
        )
        out = out.transpose(1, 2) * gate.sigmoid()
        return h + attn.o_proj(out.reshape(b, c, -1))

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor, copies: int) -> torch.Tensor:
        """Logits (batch, tokens, 3) of the last copy's tokens. `ids` are right-padded copies;
        every mixer is causal, so a text's positions never see its padding."""
        b, width = ids.shape
        n = lengths * copies
        pos = torch.arange(width, device=ids.device)
        x = self.text.embed_tokens(ids)
        cos_sin = self.text.rotary_emb(x, pos.expand(b, width))
        for layer in self.text.layers[:ENCODER]:
            x = layer(x, position_embeddings=cos_sin, position_ids=pos.expand(b, width))

        chunks = -(-width // CHUNK)
        pad = chunks * CHUNK - width
        scores = self.pool(x).float().squeeze(-1).masked_fill(pos >= n[:, None], -torch.inf)
        weights = F.pad(scores, (0, pad), value=-torch.inf).view(b, chunks, CHUNK).softmax(-1)
        states = F.pad(x, (0, 0, 0, pad)).view(b, chunks, CHUNK, -1)
        # a chunk past a text's end has no position: a zero query
        h = (weights.nan_to_num(0.0)[..., None] * states).sum(2).to(x.dtype)

        c = torch.arange(chunks, device=ids.device)
        anchors = torch.minimum(c * CHUNK + CHUNK - 1, n[:, None] - 1)
        start = c // 4 * SPAN
        window = (pos >= start[:, None] - BEFORE) & (pos < start[:, None] + AFTER)
        real = c < -(-n[:, None] // CHUNK)
        # a padding chunk also sees padding keys, so no row is all masked
        visible = (window & ((pos < n[:, None, None]) | ~real[:, :, None]))[:, None]

        attn = self.donor.self_attn
        mem = self.donor.input_layernorm(x)
        k = attn.k_norm(attn.k_proj(mem).view(b, width, -1, attn.head_dim)).transpose(1, 2)
        k = rope(k, pos.expand(b, width))
        v = attn.v_proj(mem).view(b, width, -1, attn.head_dim).transpose(1, 2)
        h = self.cross(h, self.donor.input_layernorm, attn, k, v, anchors, visible)
        layers: list[Qwen3_5DecoderLayer] = list(self.text.layers[ENCODER:])  # ty: ignore[invalid-assignment]
        for layer in layers:
            if layer.block_type == "linear_attention":
                h = layer(h, position_embeddings=None)
            else:
                h = self.cross(h, layer.input_layernorm, layer.self_attn, k, v, anchors, visible)
                h = h + layer.mlp(layer.post_attention_layernorm(h))

        tokens = int(lengths.max())
        at = (lengths[:, None] * (copies - 1) + torch.arange(tokens, device=ids.device)).clamp(
            max=width - 1
        )
        x = x.gather(1, at[..., None].expand(-1, -1, x.shape[-1]))
        token = self.head.token(self.text.norm(x))
        context = self.head.context(self.text.norm(h))
        context = context.gather(1, (at // CHUNK)[..., None].expand(-1, -1, context.shape[-1]))
        features = F.gelu(self.head.norm(token + context))
        return self.head.out(features).float()
