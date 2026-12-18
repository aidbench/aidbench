"""The Ouroboros model (`modeling/model.py`): the merged Qwen3-1.7B backbone and its task heads,
the segment and mixed heads on the last position's state, the token head on the second copy's."""

import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoModel

N_BUCKETS = 15


class OuroborosModel(nn.Module):
    def __init__(self, backbone: nn.Module, hidden: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.heads = nn.ModuleDict(
            {
                "segment": nn.Linear(hidden, N_BUCKETS),
                "token": nn.Linear(hidden, 3),
                "mixed": nn.Linear(hidden, 2),
                "humanizer": nn.Linear(hidden, 4),  # in the checkpoint, not read
            }
        )

    @staticmethod
    def load(repo: str, revision: str, device: torch.device) -> OuroborosModel:
        """The backbone with SDPA and the heads, both in bf16, as `load_pretrained` builds them."""
        backbone = AutoModel.from_pretrained(
            repo, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        model = OuroborosModel(backbone, backbone.config.hidden_size)
        path = hf_hub_download(repo, "heads.pt", revision=revision)
        model.heads.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.heads.to(torch.bfloat16)
        return model.to(device).eval()

    def forward(
        self, ids: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For windows of `lengths` tokens fed twice: the segment logits (batch, 15), the mixed
        logits (batch, 2) at the last real position, the token logits (batch, longest, 3) of the
        second copy, under bf16 autocast."""
        with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16):
            hidden = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
            hidden = hidden.to(self.heads["segment"].weight.dtype)
            rows = torch.arange(len(ids), device=ids.device)
            pooled = hidden[rows, 2 * lengths - 1]
            at = lengths[:, None] + torch.arange(int(lengths.max()), device=ids.device)
            at = at.clamp(max=hidden.shape[1] - 1)
            second = hidden.gather(1, at[..., None].expand(-1, -1, hidden.shape[-1]))
            return (
                self.heads["segment"](pooled),
                self.heads["mixed"](pooled),
                self.heads["token"](second),
            )
