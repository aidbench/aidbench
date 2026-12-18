"""Spotext's scoring, from `competition/spotext_eval.py` of its Halo fork: the Repeat2 windows, the
running mean of each token's layer-27 and layer-36 states over them, and the document score of its
locked probe blended with its token head (Ramp-128).

Copied from gitcommit90/halo@028b70d1a532d6c9f0a9b1c67dea8a5e35e50117, Apache-2.0 (its card:
"separable evaluation and inference code is Apache-2.0"). Kept: `scoring_windows` and
`ramp128_score` unchanged but for annotations; the running-mean update and the trained-model
branch of `evaluate_model`'s per-document loop as `running_mean` and `document_score`, the same
operations in the same order. Left out: the base-model random-head branch, its metrics and CLI."""

import torch
from torch.nn import functional as F

WIN = 512
STRIDE = 256
RAMP_MAX_W = 0.25
RAMP_TOKENS = 128.0


def scoring_windows(n_tokens: int, win: int = WIN, stride: int = STRIDE) -> list[tuple[int, int]]:
    """Overlapping Repeat2 window spans covering [0, n_tokens)."""
    if n_tokens <= 0:
        return []
    if n_tokens <= win:
        return [(0, n_tokens)]
    spans: list[tuple[int, int]] = []
    start = 0
    while start + win < n_tokens:
        spans.append((start, start + win))
        start += stride
    spans.append((n_tokens - win, n_tokens))
    return spans


def ramp128_score(s_probe: float, s_tok: float, n_tokens: int, max_w: float = RAMP_MAX_W) -> float:
    if max_w <= 0.0:
        return float(s_probe)
    w = max_w * max(0.0, 1.0 - n_tokens / RAMP_TOKENS)
    return float((1.0 - w) * s_probe + w * s_tok)


def running_mean(h: torch.Tensor, count: torch.Tensor, seg: torch.Tensor) -> None:
    """Adds a window's states `seg` (n, 2, D) to the bf16 running means `h` of its tokens, of
    which `count` windows were seen so far; both in place."""
    if (count == 0).all():
        h.copy_(seg)
    else:
        ct = count.float().view(-1, 1, 1)
        h.copy_(((h.float() * ct + seg.float()) / (ct + 1.0)).to(torch.bfloat16))
    count += 1


def document_score(
    hd: torch.Tensor,
    w_head: torch.Tensor,
    b_head: torch.Tensor,
    probe: dict[str, torch.Tensor],
) -> float:
    """The Ramp-128 score of a text from its tokens' mean states `hd` (n, 2, D) in fp32: its token
    head on layer 36, then its probe on the states' means and spreads and the head's outputs."""
    ln, d = hd.shape[0], hd.shape[2]
    device = hd.device
    h27_d, h36_d = hd[:, 0, :], hd[:, 1, :]
    lg = h36_d @ w_head.T + b_head
    lp = F.log_softmax(lg, dim=-1)
    pr = lp.exp()
    lab = pr.argmax(-1)
    lp_mean = lp.mean(0)
    lp_max = lp.max(0).values
    pr_mean = pr.mean(0)
    frac_t = torch.tensor([(lab == c).float().mean().item() for c in range(3)], device=device)
    m27 = h27_d.mean(0)
    s27 = h27_d.std(0, unbiased=False) if ln > 1 else torch.zeros(d, device=device)
    m36 = h36_d.mean(0)
    s36 = h36_d.std(0, unbiased=False) if ln > 1 else torch.zeros(d, device=device)

    feat = torch.cat([m27, s27, m36, s36, lp_mean, lp_max, pr_mean, frac_t], dim=0)
    w_std = float(min(max((ln - 5.0) / 15.0, 0.0), 1.0))
    fs = (feat - probe["mu"]) / probe["sd"]
    fs[d : 2 * d] *= w_std
    fs[3 * d : 4 * d] *= w_std

    p_prb = F.softmax(probe["W"] @ fs + probe["b"], dim=-1).cpu().tolist()
    s_prb = float(p_prb[1] + 0.5 * p_prb[2])
    pm_list = pr_mean.cpu().tolist()
    s_tok = float(pm_list[1] + 0.5 * pm_list[2])
    return ramp128_score(s_prb, s_tok, ln)
