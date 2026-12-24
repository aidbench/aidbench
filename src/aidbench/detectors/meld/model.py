"""MELD's model and scoring, as `Scorer.score` of its `meld.py` scores a text:
- `canonicalize`, then up to `cap_tokens` tokens split into consecutive windows of `window`
  tokens, each with its own CLS and SEP, no overlap;
- fp32 without autocast; every token gets a score, the soft maximum over generator families of
  the family's logit minus the nearest human anchor's;
- a text's score is the mean of the top `rho` share of its tokens' scores, over all its windows.

A text with no tokens scores `FLOOR` (its script raises)."""

import json
import math

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from aidbench.detectors.meld.prep import canonicalize

FLOOR = -30.0  # below any text's score: token margins are clamped at -30
# the forward passes of some texts' windows, each window's text, and how many texts
type Windows = tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], list[int], int]


class MeldModel(nn.Module):
    """The `Meld` module of `meld.py` with its parameter names, down to the token scores."""

    gen_member: torch.Tensor  # a buffer: each generator prototype's family, one-hot

    def __init__(self, backbone: nn.Module, cfg: dict) -> None:
        super().__init__()
        rank = cfg["style_rank"]
        family = torch.tensor(cfg["generator_family"])  # each generator prototype's family
        self.backbone = backbone
        self.style_proj = nn.Linear(cfg["backbone_hidden_size"], rank, bias=False)
        self.style_ln = nn.LayerNorm(rank)
        self.human_anchors = nn.Parameter(torch.zeros(cfg["n_human_anchors"], rank))
        self.gen_protos = nn.Parameter(torch.zeros(len(family), rank))
        self.gen_bias = nn.Parameter(torch.zeros(len(family)))
        self.log_tau = nn.Parameter(torch.zeros(()))
        self.op_protos = nn.Parameter(torch.zeros(cfg["n_ops"], rank))  # the task head, unused
        self.op_bias = nn.Parameter(torch.zeros(cfg["n_ops"]))
        member = torch.zeros(len(family), cfg["n_families"], dtype=torch.bool)
        member[torch.arange(len(family)), family] = True
        self.register_buffer("gen_member", member, persistent=False)
        self.tau_agg = cfg["tau_agg"]

    def sqdist(self, u: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        norms = (points * points).sum(-1).view(1, 1, -1)
        return (u * u).sum(-1, keepdim=True) - 2.0 * u @ points.t() + norms

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        u = self.style_ln(self.style_proj(hidden.last_hidden_state.float()))
        tau = self.log_tau.clamp(-4.0, 4.0).exp()
        human = (-tau * self.sqdist(u, self.human_anchors)).max(dim=-1, keepdim=True).values
        generator = -tau * self.sqdist(u, self.gen_protos) + self.gen_bias.view(1, 1, -1)
        # a family's logit is its nearest member prototype's
        families = torch.where(
            self.gen_member, generator.unsqueeze(-1), generator.new_tensor(float("-inf"))
        ).amax(dim=2)
        margins = (families - human).clamp(-30.0, 30.0)
        return self.tau_agg * torch.logsumexp(margins / self.tau_agg, dim=-1)


class Scorer:
    def __init__(
        self, repo: str, revision: str, window: int, batch: int, device: torch.device
    ) -> None:
        self.window = window  # tokens of a window, with CLS and SEP
        self.batch = batch  # windows per forward pass
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(  # ty: ignore[invalid-assignment]
            repo, revision=revision
        )
        with open(hf_hub_download(repo, "meld_config.json", revision=revision)) as file:
            cfg = json.load(file)
        if cfg["null_reduction"] != "max":
            raise ValueError(f"{repo}: null_reduction {cfg['null_reduction']} is not built")
        self.cap = cfg["cap_tokens"]
        self.rho = cfg["rho"]
        self.cut = cfg["score_offsets"]["overall"]["fpr_0.01"]
        backbone = AutoModel.from_config(
            AutoConfig.from_pretrained(repo, revision=revision), attn_implementation="sdpa"
        )
        self.model = MeldModel(backbone, cfg)
        weights = load_file(hf_hub_download(repo, "model.safetensors", revision=revision))
        for old, new in (("family_protos", "gen_protos"), ("family_bias", "gen_bias")):
            if old in weights:
                weights[new] = weights.pop(old)
        self.model.load_state_dict(weights)
        self.model.to(device).eval()

    def prepare(self, texts: list[str]) -> Windows:
        size = self.window - 2  # content tokens of a window
        windows, owners = [], []
        for j, text in enumerate(texts):
            ids = self.tokenizer(canonicalize(text), add_special_tokens=False, verbose=False)
            ids = ids["input_ids"][: self.cap]
            for start in range(0, len(ids), size):
                windows.append(ids[start : start + size])
                owners.append(j)
        step = self.batch
        passes = [self.encode(windows[s : s + step]) for s in range(0, len(windows), step)]
        return passes, owners, len(texts)

    @torch.inference_mode()
    def score(self, batch: Windows) -> list[float]:
        passes, owners, texts = batch
        tokens: list[list[torch.Tensor]] = [[] for _ in range(texts)]  # content scores per text
        owner = iter(owners)
        for ids, mask, content in passes:
            for row, keep in zip(self.model(ids, mask), content, strict=True):
                tokens[next(owner)].append(row[keep])
        out = []
        for mine in tokens:
            if not mine:
                out.append(FLOOR)
                continue
            ranked = torch.cat(mine).sort(descending=True).values
            out.append(ranked[: max(1, math.ceil(len(ranked) * self.rho))].mean().item())
        return out

    def encode(self, windows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Input ids and attention mask of windows with CLS and SEP, and their content tokens."""
        width = max(len(w) for w in windows) + 2
        ids = torch.full((len(windows), width), self.tokenizer.pad_token_id)
        mask = torch.zeros_like(ids)
        content = torch.zeros_like(ids, dtype=torch.bool)  # without CLS, SEP and padding
        for r, window in enumerate(windows):
            ids[r, 0] = self.tokenizer.cls_token_id
            ids[r, 1 : 1 + len(window)] = torch.tensor(window, dtype=torch.long)
            ids[r, 1 + len(window)] = self.tokenizer.sep_token_id
            mask[r, : len(window) + 2] = 1
            content[r, 1 : 1 + len(window)] = True
        return ids, mask, content
