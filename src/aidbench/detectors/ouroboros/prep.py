"""Ouroboros's decoding of a text's window outputs into a verdict, from its package:
- `window_bounds` (`data/dataset.py`);
- the bucket basis and `segment_prior` (`labels.py`);
- `aggregate` with its centre weights (`infer/windows.py`);
- the unary of its fitted `Calibrator` (`infer/calibration.py`);
- the Potts CRF (`infer/crf.py`): `decode` with Viterbi and forward-backward;
- `split_sentences` (`data/clauses.py`);
- `sentence_majority_vote`, `enforce_min_segments`, `build_segments` and the fractions and label of
  `postprocess` (`infer/postprocess.py`).

Copied from Jourdelune/ouroboros-detector@9088b72e33ee989b078d45fbc42c631978a8efcf, Apache-2.0.
Kept: the code, unchanged but for annotations, wrapped lines, and the dataclasses of windows,
observations, segments and the calibrator flattened into arrays, tuples and arguments. Left out:
training, calibration fitting, the clause splitters and the identity calibrator. Non-ASCII
characters are written as named escapes."""

import re

import numpy as np

N_STATES = 3
N_BUCKETS = 15
HUMAN, ASSISTED, AI = 0, 1, 2
# Sentence terminators, allowing a trailing quote or bracket (Section 4.3.3).
_SENTENCE_END = re.compile(
    r"(?<=[.!?\N{HORIZONTAL ELLIPSIS}])"
    r"[\"'\N{RIGHT DOUBLE QUOTATION MARK}\N{RIGHT SINGLE QUOTATION MARK}\)\]]*\s+|\n\s*\n"
)


def window_bounds(n_tokens: int, window: int, stride: int) -> list[tuple[int, int]]:
    """Overlapping windows of at most ``window`` tokens; the last is end-anchored."""
    if n_tokens <= window:
        return [(0, n_tokens)]
    bounds = []
    start = 0
    while start + window < n_tokens:
        bounds.append((start, start + window))
        start += stride
    bounds.append((n_tokens - window, n_tokens))
    # De-duplicate while preserving order.
    seen = set()
    unique = []
    for b in bounds:
        if b not in seen:
            seen.add(b)
            unique.append(b)
    return unique


def triangular_basis(f: np.ndarray | float) -> np.ndarray:
    """Equations (1)-(3): project a weighted AI fraction onto three class anchors."""
    f = np.asarray(f, dtype=np.float64)
    phi_human = np.maximum(0.0, 1.0 - 2.0 * f)
    phi_assisted = np.maximum(0.0, 1.0 - 2.0 * np.abs(f - 0.5))
    phi_ai = np.maximum(0.0, 2.0 * f - 1.0)
    return np.stack([phi_human, phi_assisted, phi_ai], axis=-1)


#: Precomputed basis matrix B[b, c] = phi_c(f_b) for the 15 bucket centres.
BUCKET_BASIS = triangular_basis(np.linspace(0.0, 1.0, N_BUCKETS))


def segment_prior(bucket_probs: np.ndarray) -> np.ndarray:
    """Ternary document prior pi_w(c) from a 15-bucket distribution (Section 4.3.3)."""
    weighted = np.asarray(bucket_probs, dtype=np.float64) @ BUCKET_BASIS
    total = weighted.sum(axis=-1, keepdims=True)
    return weighted / np.maximum(total, 1e-12)


def _center_weights(lo: int, hi: int) -> np.ndarray:
    """Triangular weights peaking at the window centre, used for mixed evidence."""
    n = hi - lo
    positions = np.arange(n)
    center = (n - 1) / 2.0
    half = max(center, 1.0)
    return np.maximum(0.05, 1.0 - np.abs(positions - center) / half)


def aggregate(
    n: int,
    windows: list[tuple[int, int, np.ndarray, np.ndarray, float]],
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse overlapping window observations into one feature row per token.

    `windows` are (lo, hi, segment_probs (15,), token_logits (hi - lo, 3), mixed_prob). Token and
    segment logits are averaged across every window containing the token; the mixed log-odds
    are averaged with center weighting so a window speaks loudest about the tokens at its middle.
    Returns the features (N, 6) and the mixed log-odds (N,).
    """
    token_sum = np.zeros((n, 3))
    segment_sum = np.zeros((n, 3))
    counts = np.zeros(n)
    mixed_sum = np.zeros(n)
    mixed_weight = np.zeros(n)

    for lo, hi, segment_probs, token_logits, mixed_prob in windows:
        token_sum[lo:hi] += token_logits
        prior = segment_prior(segment_probs)
        segment_sum[lo:hi] += np.log(np.clip(prior, eps, None))[None, :]
        counts[lo:hi] += 1.0

        q = min(max(mixed_prob, eps), 1 - eps)
        weights = _center_weights(lo, hi)
        mixed_sum[lo:hi] += weights * np.log(q / (1 - q))
        mixed_weight[lo:hi] += weights

    counts = np.maximum(counts, 1.0)
    features = np.concatenate([token_sum / counts[:, None], segment_sum / counts[:, None]], axis=1)
    mixed_logodds = mixed_sum / np.maximum(mixed_weight, eps)
    return features, mixed_logodds


def unary(features: np.ndarray, calibrator: dict) -> np.ndarray:
    """``(N, 6)`` features -> ``(N, 3)`` unary potentials, of a fitted calibrator."""
    w = np.asarray(calibrator["weights"])  # (3, 6)
    intercepts = np.asarray(calibrator["intercepts"])[None, :]
    return features @ w.T + intercepts + np.asarray(calibrator["deltas"])[None, :]


def potts_transitions(mixed_logodds: np.ndarray, lam: float, gamma: float) -> np.ndarray:
    """``(N-1, 3, 3)`` transition potentials, one matrix per boundary."""
    off = np.minimum(0.0, -lam + gamma * np.asarray(mixed_logodds, dtype=np.float64))
    trans = np.repeat(off[:, None, None], N_STATES, axis=1).repeat(N_STATES, axis=2)
    diag = np.arange(N_STATES)
    trans[:, diag, diag] = 0.0
    return trans


def viterbi(unary: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Multiclass Viterbi decoding. ``unary`` is ``(N, 3)``, ``trans`` ``(N-1, 3, 3)``."""
    n = unary.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    scores = unary[0].copy()
    backpointers = np.zeros((n - 1, N_STATES), dtype=np.int64)
    for i in range(1, n):
        candidates = scores[:, None] + trans[i - 1]
        backpointers[i - 1] = candidates.argmax(axis=0)
        scores = candidates.max(axis=0) + unary[i]
    path = np.zeros(n, dtype=np.int64)
    path[-1] = int(scores.argmax())
    for i in range(n - 2, -1, -1):
        path[i] = backpointers[i, path[i + 1]]
    return path


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    peak = np.max(a, axis=axis, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    return np.squeeze(peak, axis=axis) + np.log(np.sum(np.exp(a - peak), axis=axis))


def forward_backward(unary: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Numerically stable marginals ``P(T_i = c | observations)``, shape ``(N, 3)``."""
    n = unary.shape[0]
    if n == 0:
        return np.zeros((0, N_STATES))

    alpha = np.zeros((n, N_STATES))
    alpha[0] = unary[0]
    for i in range(1, n):
        alpha[i] = _logsumexp(alpha[i - 1][:, None] + trans[i - 1], axis=0) + unary[i]

    beta = np.zeros((n, N_STATES))
    for i in range(n - 2, -1, -1):
        beta[i] = _logsumexp(trans[i] + unary[i + 1][None, :] + beta[i + 1][None, :], axis=1)

    log_marginals = alpha + beta
    log_marginals -= _logsumexp(log_marginals, axis=1)[:, None]
    return np.exp(log_marginals)


def decode(
    unary: np.ndarray, mixed_logodds: np.ndarray, lam: float, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(viterbi_labels, token_marginals)``."""
    n = unary.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, N_STATES))
    if n == 1:
        probs = np.exp(unary - _logsumexp(unary, axis=1)[:, None])
        return unary.argmax(axis=1), probs
    trans = potts_transitions(mixed_logodds[: n - 1], lam, gamma)
    return viterbi(unary, trans), forward_backward(unary, trans)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Split into sentences, keeping character offsets aligned with ``text``."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        if end > cursor and text[cursor:end].strip():
            spans.append((cursor, end))
            cursor = end
    if cursor < len(text) and text[cursor:].strip():
        spans.append((cursor, len(text)))
    if not spans and text:
        spans = [(0, len(text))]
    return spans


def sentence_majority_vote(
    labels: np.ndarray, offsets: list[tuple[int, int]], text: str
) -> np.ndarray:
    """Replace every token label in a sentence by that sentence's majority label.

    Tokens are assigned to sentences by character midpoint; ties are broken
    deterministically towards the lower class index (Section 4.3.3).
    """
    if len(labels) == 0:
        return labels
    sentences = split_sentences(text)
    if not sentences:
        return labels
    bounds = np.array([s[0] for s in sentences], dtype=np.float64)
    mids = np.array([(a + b) / 2.0 for a, b in offsets], dtype=np.float64)
    assignment = np.clip(np.searchsorted(bounds, mids, side="right") - 1, 0, len(sentences) - 1)

    out = labels.copy()
    for sentence_idx in range(len(sentences)):
        mask = assignment == sentence_idx
        if not mask.any():
            continue
        counts = np.bincount(labels[mask], minlength=3)
        out[mask] = int(counts.argmax())  # argmax breaks ties towards class 0
    return out


def enforce_min_segments(labels: np.ndarray, min_tokens: int) -> np.ndarray:
    """Repeatedly merge the first run shorter than ``min_tokens`` into a neighbor."""
    if len(labels) == 0 or min_tokens <= 1:
        return labels
    labels = labels.copy()
    while True:
        runs = _runs(labels)
        if len(runs) <= 1:
            return labels
        target = next((r for r in runs if r[1] - r[0] < min_tokens), None)
        if target is None:
            return labels
        idx = runs.index(target)
        prev_run = runs[idx - 1] if idx > 0 else None
        next_run = runs[idx + 1] if idx + 1 < len(runs) else None
        if prev_run is None:
            assert next_run is not None
            label = next_run[2]
        elif next_run is None:
            label = prev_run[2]
        elif prev_run[2] == next_run[2]:
            label = prev_run[2]
        else:
            prev_len = prev_run[1] - prev_run[0]
            next_len = next_run[1] - next_run[0]
            if prev_len > next_len:
                label = prev_run[2]
            elif next_len > prev_len:
                label = next_run[2]
            else:
                label = min(prev_run[2], next_run[2])  # deterministic tie-break
        labels[target[0] : target[1]] = label


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    runs: list[tuple[int, int, int]] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((start, i, int(labels[start])))
            start = i
    return runs


def build_segments(
    labels: np.ndarray, offsets: list[tuple[int, int]], text: str
) -> list[tuple[int, int, int]]:
    """Coalesce equal-label runs into a complete partition of the character sequence:
    (start, end, label) per segment, without its confidence."""
    if len(labels) == 0:
        return [(0, len(text), HUMAN)]
    segments: list[tuple[int, int, int]] = []
    for lo, hi, label in _runs(labels):
        start = offsets[lo][0] if not segments else segments[-1][1]
        end = offsets[hi - 1][1]
        segments.append((start, end, label))
    segments[0] = (0, segments[0][1], segments[0][2])
    segments[-1] = (segments[-1][0], len(text), segments[-1][2])
    return segments


def postprocess(
    features: np.ndarray,
    mixed_logodds: np.ndarray,
    offsets: list[tuple[int, int]],
    text: str,
    calibrator: dict,
    cfg: dict,
) -> tuple[float, str]:
    """Run the full Section 4.3 decoder on one document's aggregated observations: its
    weighted AI fraction and document label (human, mixed or ai)."""
    labels, _ = decode(
        unary(features, calibrator),
        mixed_logodds,
        calibrator["smoothness_lambda"],
        calibrator["mixed_gamma"],
    )
    voted = sentence_majority_vote(labels, offsets, text)
    constrained = enforce_min_segments(voted, cfg["min_segment_tokens"])
    segments = build_segments(constrained, offsets, text)

    total_chars = max(1, len(text))
    counts = [0.0, 0.0, 0.0]
    for start, end, label in segments:
        counts[label] += end - start
    human, assisted, generated = (c / total_chars for c in counts)
    f_ai = (0.5 * counts[ASSISTED] + counts[AI]) / total_chars

    if human >= cfg["human_fraction_threshold"]:
        document_label = "human"
    elif (generated + assisted) >= cfg["ai_fraction_threshold"] and (
        generated >= cfg["ai_fraction_threshold"]
    ):
        document_label = "ai"
    else:
        document_label = "mixed"
    return f_ai, document_label
