"""OpenPangram's model, `Qwen3_5ForTextDetection` of its `qwen35_detection.py` rebuilt from plain
transformers modules, so no remote code runs: a Qwen3.5-0.8B text tower and five linear heads,
read at `repeat2=True`: the token head on the second copy, the others on the second copy's mean
state."""

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
)


class OpenPangramModel(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig) -> None:
        super().__init__()
        self.model = Qwen3_5TextModel(config)
        h = config.hidden_size
        self.score_head = nn.Linear(h, 4)  # 4 buckets of AI involvement
        self.segment_head = nn.Linear(h, 15)  # 15 ordinal bins of it
        self.token_head = nn.Linear(h, 3)  # Human, AI-Assisted, AI-Generated
        self.mixed_head = nn.Linear(h, 2)  # in the checkpoint, not read
        self.humanizer_head = nn.Linear(h, 4)  # in the checkpoint, not read

    @staticmethod
    def load(repo: str, revision: str, device: torch.device) -> OpenPangramModel:
        """Every tensor of `model.safetensors`, in bf16 as its card runs it."""
        config = Qwen3_5TextConfig.from_pretrained(repo, revision=revision)
        with torch.device("meta"):
            model = OpenPangramModel(config)
        weights = load_file(
            hf_hub_download(repo, "model.safetensors", revision=revision), device=str(device)
        )
        model.load_state_dict({k: v.to(torch.bfloat16) for k, v in weights.items()}, assign=True)
        # the rotary frequencies are a buffer the checkpoint does not hold
        model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config).to(device)
        return model.eval()

    def forward(
        self, ids: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For texts of `lengths` tokens fed twice, right-padded after both copies: the score
        (batch, 4) and segment (batch, 15) logits of the second copy's mean state and its token
        logits (batch, longest, 3), as its `forward` gives them for one unpadded text."""
        hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        at = lengths[:, None] + torch.arange(int(lengths.max()), device=ids.device)
        seen = at < 2 * lengths[:, None]
        at = at.clamp(max=hidden.shape[1] - 1)
        supervised = hidden.gather(1, at[..., None].expand(-1, -1, hidden.shape[-1]))
        weight = seen[..., None].to(supervised.dtype)
        pooled = (supervised * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1)
        return self.score_head(pooled), self.segment_head(pooled), self.token_head(supervised)
