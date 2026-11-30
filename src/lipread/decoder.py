"""Greedy and prefix beam search CTC decoders with frame alignment insights."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch

from lipread.vocab import DEFAULT_VOCAB, Vocab

_NEG_INF = -float("inf")


@dataclass
class FrameDecodeInfo:
    """Per-frame CTC alignment detail for visual inspection."""

    frame_tokens: list[int]
    frame_labels: list[str]
    frame_confidences: list[float]
    collapsed_text: str


def _logsumexp2(a: float, b: float) -> float:
    if a == _NEG_INF:
        return b
    if b == _NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _to_numpy_log_probs(log_probs: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(log_probs, torch.Tensor):
        arr = log_probs.detach().cpu().float().numpy()
    else:
        arr = np.asarray(log_probs, dtype=np.float32)
    return arr


def ctc_greedy_decode_single(
    log_probs_2d: torch.Tensor | np.ndarray,
    length: int | None = None,
    vocab: Vocab = DEFAULT_VOCAB,
) -> FrameDecodeInfo:
    """Greedy-decode a single (T, V) log-probability matrix."""
    arr = _to_numpy_log_probs(log_probs_2d)
    if length is not None:
        arr = arr[:length]

    if arr.shape[0] == 0:
        return FrameDecodeInfo([], [], [], "")

    best_indices = np.argmax(arr, axis=-1).tolist()
    probs = np.exp(arr[np.arange(arr.shape[0]), best_indices]).tolist()
    labels = [vocab.idx_to_char.get(int(idx), "?") for idx in best_indices]
    collapsed = vocab.ctc_collapse(best_indices)
    return FrameDecodeInfo(
        frame_tokens=[int(i) for i in best_indices],
        frame_labels=labels,
        frame_confidences=[float(p) for p in probs],
        collapsed_text=collapsed,
    )


def ctc_greedy_decode(
    log_probs: torch.Tensor | np.ndarray,
    lengths: Sequence[int] | torch.Tensor | None = None,
    vocab: Vocab = DEFAULT_VOCAB,
) -> list[str]:
    """Greedy-decode a batch (B, T, V) of CTC log-probabilities."""
    arr = _to_numpy_log_probs(log_probs)
    if arr.ndim == 2:
        length_val = int(lengths[0]) if lengths is not None else None
        return [ctc_greedy_decode_single(arr, length_val, vocab).collapsed_text]

    batch_size = arr.shape[0]
    len_list = (
        [int(x) for x in lengths]
        if lengths is not None
        else [arr.shape[1]] * batch_size
    )
    return [
        ctc_greedy_decode_single(arr[i], len_list[i], vocab).collapsed_text
        for i in range(batch_size)
    ]


def ctc_prefix_beam_search_single(
    log_probs_2d: torch.Tensor | np.ndarray,
    beam_width: int = 10,
    length: int | None = None,
    vocab: Vocab = DEFAULT_VOCAB,
    top_k_chars: int = 8,
) -> tuple[str, float]:
    """Run CTC prefix beam search in log space on a single (T, V) sequence."""
    arr = _to_numpy_log_probs(log_probs_2d)
    if length is not None:
        arr = arr[:length]
    t_steps, vocab_size = arr.shape
    if t_steps == 0:
        return "", 0.0

    blank = vocab.blank_idx
    # beam state: prefix tuple -> (p_blank, p_non_blank)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, _NEG_INF)}
    k = min(vocab_size, max(top_k_chars, beam_width))

    for t in range(t_steps):
        frame_lp = arr[t]
        next_beams: dict[tuple[int, ...], list[float]] = defaultdict(
            lambda: [_NEG_INF, _NEG_INF]
        )

        # Keep blank and top-k highest scoring non-blank tokens for speed without losing top paths.
        top_tokens = np.argpartition(frame_lp, -k)[-k:].tolist()
        candidate_tokens = set(int(tok) for tok in top_tokens)
        candidate_tokens.discard(blank)
        lp_blank = float(frame_lp[blank])

        for prefix, (p_b, p_nb) in beams.items():
            total_p = _logsumexp2(p_b, p_nb)
            # 1) Extend with blank: prefix remains unchanged.
            nb_b, _ = next_beams[prefix]
            next_beams[prefix][0] = _logsumexp2(nb_b, total_p + lp_blank)

            # 2) Extend with non-blank character.
            for c in candidate_tokens:
                lp_c = float(frame_lp[c])
                if prefix and prefix[-1] == c:
                    # Repeated char without blank stays on same prefix from p_nb.
                    next_beams[prefix][1] = _logsumexp2(
                        next_beams[prefix][1], p_nb + lp_c
                    )
                    # Repeated char separated by blank forms prefix + (c,) from p_b.
                    ext = prefix + (c,)
                    next_beams[ext][1] = _logsumexp2(next_beams[ext][1], p_b + lp_c)
                else:
                    ext = prefix + (c,)
                    next_beams[ext][1] = _logsumexp2(next_beams[ext][1], total_p + lp_c)

        # Prune to top beam_width prefixes.
        scored = [
            (prefix, (_logsumexp2(vals[0], vals[1]), vals[0], vals[1]))
            for prefix, vals in next_beams.items()
        ]
        scored.sort(key=lambda item: item[1][0], reverse=True)
        beams = {prefix: (pb, pnb) for prefix, (_, pb, pnb) in scored[:beam_width]}

    best_prefix, (best_pb, best_pnb) = max(
        beams.items(), key=lambda item: _logsumexp2(item[1][0], item[1][1])
    )
    best_score = _logsumexp2(best_pb, best_pnb)
    return vocab.decode(best_prefix, skip_blank=True), float(best_score)


def ctc_prefix_beam_search(
    log_probs: torch.Tensor | np.ndarray,
    beam_width: int = 10,
    lengths: Sequence[int] | torch.Tensor | None = None,
    vocab: Vocab = DEFAULT_VOCAB,
) -> list[str]:
    """Run CTC prefix beam search over a batch (B, T, V) of log-probabilities."""
    arr = _to_numpy_log_probs(log_probs)
    if arr.ndim == 2:
        length_val = int(lengths[0]) if lengths is not None else None
        text, _ = ctc_prefix_beam_search_single(
            arr, beam_width=beam_width, length=length_val, vocab=vocab
        )
        return [text]

    batch_size = arr.shape[0]
    len_list = (
        [int(x) for x in lengths]
        if lengths is not None
        else [arr.shape[1]] * batch_size
    )
    results: list[str] = []
    for i in range(batch_size):
        text, _ = ctc_prefix_beam_search_single(
            arr[i], beam_width=beam_width, length=len_list[i], vocab=vocab
        )
        results.append(text)
    return results
