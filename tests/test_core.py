"""Unit tests for config, vocabulary, metrics, CTC decoders, and LipReadNet model."""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn

from lipread.config import ModelConfig, load_config
from lipread.decoder import (
    ctc_greedy_decode,
    ctc_greedy_decode_single,
    ctc_prefix_beam_search,
)
from lipread.metrics import (
    compute_error_metrics,
    compute_speaker_breakdown,
    compute_word_slot_accuracy,
    levenshtein_trace,
    sample_cer,
    sample_wer,
)
from lipread.model import LipReadNet
from lipread.vocab import BLANK_IDX, VOCAB_SIZE, Vocab, parse_align_text


def test_vocab_align_parsing_and_ctc_collapse() -> None:
    raw = """0 23750 sil
23750 29500 bin
29500 34000 blue
34000 35500 at
35500 41000 f
41000 47250 two
47250 53000 now
53000 74500 sil
"""
    transcript, alignments = parse_align_text(raw)
    assert transcript == "bin blue at f two now"
    assert len(alignments) == 6
    assert alignments[0].word == "bin"

    vocab = Vocab()
    assert vocab.size == VOCAB_SIZE == 28
    encoded = vocab.encode(transcript)
    assert vocab.decode(encoded) == transcript

    # Repeated letters separated by blank must survive CTC collapse; adjacent repeats collapse.
    b = vocab.char_to_idx["b"]
    l = vocab.char_to_idx["l"]
    u = vocab.char_to_idx["u"]
    e = vocab.char_to_idx["e"]
    o = vocab.char_to_idx["o"]
    sp = vocab.char_to_idx[" "]
    seq = [BLANK_IDX, b, b, l, u, e, sp, b, o, BLANK_IDX, o, BLANK_IDX]
    assert vocab.ctc_collapse(seq) == "blue boo"


def test_cer_and_wer_exact_counts() -> None:
    c = sample_cer("cat", "cut")
    assert c.distance == 1
    assert c.substitutions == 1
    assert c.deletions == 0
    assert c.insertions == 0
    assert math.isclose(c.error_rate, 1 / 3)

    w = sample_wer("bin blue at f two now", "bin red at two now")
    # "blue" -> "red" (sub), "f" deleted -> distance 2 over 6 words
    assert w.distance == 2
    assert w.substitutions == 1
    assert w.deletions == 1
    assert w.insertions == 0
    assert math.isclose(w.error_rate, 2 / 6)

    summary = compute_error_metrics(
        ["bin blue at f two now", "set red in a zero please"],
        ["bin blue at f two now", "set green in a zero please"],
    )
    assert summary.num_samples == 2
    assert math.isclose(summary.exact_match_rate, 0.5)
    assert summary.word_substitutions == 1
    assert math.isclose(summary.wer, 1 / 12)

    breakdown = compute_speaker_breakdown(
        [
            {"speaker_id": "s1", "reference": "bin blue", "prediction": "bin blue"},
            {"speaker_id": "s2", "reference": "bin blue", "prediction": "bin red"},
        ]
    )
    assert [row["speaker_id"] for row in breakdown] == ["s1", "s2"]
    assert breakdown[0]["wer"] == 0.0
    assert math.isclose(breakdown[1]["wer"], 0.5)

    counts, trace = levenshtein_trace(
        ["bin", "blue", "at", "f", "two", "now"],
        ["bin", "at", "k", "two", "now"],
    )
    assert counts.deletions == 1
    assert counts.substitutions == 1
    assert trace[0] == ("match", "bin", "bin")
    assert trace[1] == ("del", "blue", None)
    assert trace[-1] == ("match", "now", "now")

    slots = compute_word_slot_accuracy(
        ["bin blue at f two now", "set blue in g two soon"],
        ["bin red at f two soon", "set blue at g three soon"],
    )
    assert [s["slot"] for s in slots] == ["Command", "Color", "Preposition", "Letter", "Digit", "Adverb"]
    assert slots[0]["accuracy"] == 1.0  # Command matched 2/2
    assert math.isclose(slots[1]["accuracy"], 0.5)  # Color matched 1/2


def test_ctc_greedy_and_beam_search_decoders() -> None:
    vocab = Vocab()
    # Construct logits peaking for "b o <blank> o" -> "boo"
    t_steps = 5
    probs = np.full((t_steps, vocab.size), 1e-4, dtype=np.float32)
    probs[0, vocab.char_to_idx["b"]] = 0.9
    probs[1, vocab.char_to_idx["o"]] = 0.9
    probs[2, BLANK_IDX] = 0.9
    probs[3, vocab.char_to_idx["o"]] = 0.9
    probs[4, BLANK_IDX] = 0.9
    probs /= probs.sum(axis=-1, keepdims=True)
    log_probs = np.log(probs)

    info = ctc_greedy_decode_single(log_probs, vocab=vocab)
    assert info.collapsed_text == "boo"
    assert len(info.frame_confidences) == t_steps

    batch_lp = np.stack([log_probs, log_probs], axis=0)
    greedy = ctc_greedy_decode(batch_lp, lengths=[5, 4], vocab=vocab)
    beam = ctc_prefix_beam_search(batch_lp, beam_width=5, lengths=[5, 4], vocab=vocab)
    assert greedy == ["boo", "boo"]
    assert beam == ["boo", "boo"]


def test_lipread_net_forward_and_ctc_backward() -> None:
    cfg = ModelConfig(
        in_channels=1,
        cnn_channels=[16, 32, 48],
        proj_dim=64,
        lstm_hidden_size=64,
        lstm_num_layers=2,
        bidirectional=True,
    )
    model = LipReadNet(cfg, vocab_size=VOCAB_SIZE)
    x = torch.randn(2, 1, 30, 50, 100)
    lengths = torch.tensor([30, 22], dtype=torch.int64)

    log_probs, out_lengths = model(x, lengths)
    assert log_probs.shape == (2, 30, VOCAB_SIZE)
    assert torch.equal(out_lengths, lengths)
    # Log probabilities sum to ~1 in exp space.
    prob_sums = torch.exp(log_probs).sum(dim=-1)
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-4)

    # Verify CTCLoss backward pass succeeds with zero NaNs.
    ctc = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    vocab = Vocab()
    t1 = torch.tensor(vocab.encode("bin blue"), dtype=torch.long)
    t2 = torch.tensor(vocab.encode("set red"), dtype=torch.long)
    targets = torch.cat([t1, t2])
    target_lengths = torch.tensor([len(t1), len(t2)], dtype=torch.long)

    loss = ctc(log_probs.transpose(0, 1), targets, out_lengths, target_lengths)
    assert torch.isfinite(loss)
    loss.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert has_grad


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg.model.lstm_num_layers == 2
    assert cfg.model.bidirectional is True
    assert cfg.preprocess.mouth_height == 50
    assert cfg.preprocess.mouth_width == 100
