"""`BinaryTextDetector` of Wizard Boxer's `standalone/predict.py`, its parameter names kept."""

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoModel


class WizardBoxerModel(nn.Module):
    def __init__(self, repo: str, revision: str) -> None:
        super().__init__()
        config = AutoConfig.from_pretrained(repo, revision=revision)
        self.encoder = AutoModel.from_config(config)
        self.head = nn.Linear(config.hidden_size, 1)
        # copied into fp32 parameters: the file is fp16, and the author casts it up too
        self.load_state_dict(
            load_file(hf_hub_download(repo, "model.safetensors", revision=revision))
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).type_as(hidden)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return self.head(pooled).squeeze(-1)
