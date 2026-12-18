"""The model class of Desklib's card: DeBERTa-v3-large, mean pooling over the attention mask, one
logit."""

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput


class DesklibModel(nn.Module):
    """`DesklibAIDetectionModel` with its parameter names, so its weights load as they are."""

    def __init__(self, repo: str, revision: str) -> None:
        super().__init__()
        config = AutoConfig.from_pretrained(repo, revision=revision)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.load_state_dict(
            load_file(hf_hub_download(repo, "model.safetensors", revision=revision))
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> SequenceClassifierOutput:
        """Its forward ignores `token_type_ids`, which the tokenizer adds."""
        hidden = self.model(input_ids, attention_mask=attention_mask)[0]
        weights = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-9)
        return SequenceClassifierOutput(logits=self.classifier(pooled))
