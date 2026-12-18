"""Smaug's config and model, from `configuration_detector.py` and `modeling_detector.py` of
abacusai/Smaug-AI-Text-Detector-E4B@b8060e1fef0bf5241991cd0a4dccdfd3a4820dd9, Apache 2.0: our own
copy, so `from_pretrained` loads the repo without `trust_remote_code`. Kept: the config's fields
(as transformers 5 declares them), the model's `__init__` and `forward`. Left out: `analyze` and
its helpers, which `Smaug.predict` ports."""

from dataclasses import field

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig, PreTrainedModel
from transformers.utils import ModelOutput


class SmaugConfig(PreTrainedConfig):
    """The text encoder's own config, the two heads, the windowing and the fitted scoring
    constants."""

    model_type = "ai_text_detector"

    text_config: dict = field(default_factory=dict)
    base_model: str = ""
    window_tokens: int = 512
    window_step: int = 256
    max_tokens: int = 12000
    num_token_classes: int = 3
    num_share_buckets: int = 15
    class_names: list[str] | None = None
    scoring_params: dict = field(default_factory=dict)


class SmaugModel(PreTrainedModel):
    config_class = SmaugConfig
    base_model_prefix = "encoder"
    # the encoder runs in bfloat16; the two small heads stay in float32
    _keep_in_fp32_modules_strict: set[str] | list[str] | None = {"token_head", "window_head"}  # noqa: RUF012

    def __init__(self, config: SmaugConfig) -> None:
        super().__init__(config)
        text = dict(config.text_config)
        kind = text.pop("model_type")
        self.encoder = AutoModel.from_config(AutoConfig.for_model(kind, **text))
        hidden = self.encoder.config.hidden_size
        # per token: human / AI-assisted / AI-generated
        self.token_head = nn.Linear(hidden, config.num_token_classes)
        # per window: AI share of the window, in 15 steps from 0 to 1
        self.window_head = nn.Linear(hidden, config.num_share_buckets)
        self.post_init()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> ModelOutput:
        """Raw outputs for one batch of windows; the window head is read at the last real token
        of each row."""
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        hf = h.float()
        last = hf[torch.arange(h.shape[0], device=h.device), attention_mask.sum(1) - 1]
        return ModelOutput(token_logits=self.token_head(hf), window_logits=self.window_head(last))
