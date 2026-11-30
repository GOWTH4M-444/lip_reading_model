"""Exact Character Error Rate (CER) and Word Error Rate (WER) metrics."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class EditCounts:
    substitutions: int
    deletions: int
    insertions: int
    distance: int
    ref_length: int

    @property
    def error_rate(self) -> float:
        if self.ref_length == 0:
            return 0.0 if self.distance == 0 else float(self.distance)
        return self.distance / self.ref_length


def levenshtein_trace(
    ref: Sequence[T], hyp: Sequence[T]
) -> tuple[EditCounts, list[tuple[str, T | None, T | None]]]:
    """Compute Levenshtein edit counts and aligned (op, ref_tok, hyp_tok) sequence."""
    n = len(ref)
    m = len(hyp)
    if n == 0:
        ops = [("ins", None, h) for h in hyp]
        return EditCounts(0, 0, m, m, 0), ops
    if m == 0:
        ops = [("del", r, None) for r in ref]
        return EditCounts(0, n, 0, n, n), ops

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bp = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bp[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = j
        bp[0][j] = "ins"

    for i in range(1, n + 1):
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            h_tok = hyp[j - 1]
            if r_tok == h_tok:
                dp[i][j] = dp[i - 1][j - 1]
                bp[i][j] = "match"
            else:
                sub_cost = dp[i - 1][j - 1] + 1
                del_cost = dp[i - 1][j] + 1
                ins_cost = dp[i][j - 1] + 1

                if sub_cost <= del_cost and sub_cost <= ins_cost:
                    dp[i][j] = sub_cost
                    bp[i][j] = "sub"
                elif del_cost <= ins_cost:
                    dp[i][j] = del_cost
                    bp[i][j] = "del"
                else:
                    dp[i][j] = ins_cost
                    bp[i][j] = "ins"

    trace: list[tuple[str, T | None, T | None]] = []
    i, j = n, m
    s = d = ins = 0
    while i > 0 or j > 0:
        op = bp[i][j]
        if op == "match":
            trace.append(("match", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif op == "sub":
            trace.append(("sub", ref[i - 1], hyp[j - 1]))
            s += 1
            i -= 1
            j -= 1
        elif op == "del":
            trace.append(("del", ref[i - 1], None))
            d += 1
            i -= 1
        else:
            trace.append(("ins", None, hyp[j - 1]))
            ins += 1
            j -= 1
    trace.reverse()

    counts = EditCounts(
        substitutions=s,
        deletions=d,
        insertions=ins,
        distance=dp[n][m],
        ref_length=n,
    )
    return counts, trace


def levenshtein_alignment(ref: Sequence[T], hyp: Sequence[T]) -> EditCounts:
    """Compute Levenshtein edit distance and S/D/I counts via Wagner-Fischer DP."""
    counts, _ = levenshtein_trace(ref, hyp)
    return counts


def _normalize_for_eval(text: str) -> str:
    return " ".join(text.lower().strip().split())


def sample_cer(reference: str, hypothesis: str) -> EditCounts:
    """Compute character-level edit counts between two strings."""
    ref = list(_normalize_for_eval(reference))
    hyp = list(_normalize_for_eval(hypothesis))
    return levenshtein_alignment(ref, hyp)


def sample_wer(reference: str, hypothesis: str) -> EditCounts:
    """Compute word-level edit counts between two strings."""
    ref_words = _normalize_for_eval(reference).split()
    hyp_words = _normalize_for_eval(hypothesis).split()
    return levenshtein_alignment(ref_words, hyp_words)


@dataclass
class CorpusErrorSummary:
    num_samples: int
    cer: float
    wer: float
    mean_sample_cer: float
    mean_sample_wer: float
    exact_match_rate: float
    char_substitutions: int
    char_deletions: int
    char_insertions: int
    char_ref_length: int
    word_substitutions: int
    word_deletions: int
    word_insertions: int
    word_ref_length: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_error_metrics(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> CorpusErrorSummary:
    """Compute corpus-level CER, WER, edit breakdowns, and exact match rate."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(hypotheses)} hypotheses"
        )
    n = len(references)
    if n == 0:
        return CorpusErrorSummary(
            num_samples=0,
            cer=0.0,
            wer=0.0,
            mean_sample_cer=0.0,
            mean_sample_wer=0.0,
            exact_match_rate=0.0,
            char_substitutions=0,
            char_deletions=0,
            char_insertions=0,
            char_ref_length=0,
            word_substitutions=0,
            word_deletions=0,
            word_insertions=0,
            word_ref_length=0,
        )

    c_sub = c_del = c_ins = c_dist = c_ref = 0
    w_sub = w_del = w_ins = w_dist = w_ref = 0
    sample_cers: list[float] = []
    sample_wers: list[float] = []
    exact_matches = 0

    for ref, hyp in zip(references, hypotheses):
        ref_norm = _normalize_for_eval(ref)
        hyp_norm = _normalize_for_eval(hyp)
        if ref_norm == hyp_norm:
            exact_matches += 1

        ce = sample_cer(ref_norm, hyp_norm)
        c_sub += ce.substitutions
        c_del += ce.deletions
        c_ins += ce.insertions
        c_dist += ce.distance
        c_ref += ce.ref_length
        sample_cers.append(ce.error_rate)

        we = sample_wer(ref_norm, hyp_norm)
        w_sub += we.substitutions
        w_del += we.deletions
        w_ins += we.insertions
        w_dist += we.distance
        w_ref += we.ref_length
        sample_wers.append(we.error_rate)

    corpus_cer = c_dist / c_ref if c_ref > 0 else (0.0 if c_dist == 0 else float(c_dist))
    corpus_wer = w_dist / w_ref if w_ref > 0 else (0.0 if w_dist == 0 else float(w_dist))

    return CorpusErrorSummary(
        num_samples=n,
        cer=float(corpus_cer),
        wer=float(corpus_wer),
        mean_sample_cer=float(sum(sample_cers) / n),
        mean_sample_wer=float(sum(sample_wers) / n),
        exact_match_rate=float(exact_matches / n),
        char_substitutions=c_sub,
        char_deletions=c_del,
        char_insertions=c_ins,
        char_ref_length=c_ref,
        word_substitutions=w_sub,
        word_deletions=w_del,
        word_insertions=w_ins,
        word_ref_length=w_ref,
    )


def compute_speaker_breakdown(
    records: Iterable[dict[str, Any]],
    ref_key: str = "reference",
    hyp_key: str = "prediction",
    speaker_key: str = "speaker_id",
) -> list[dict[str, Any]]:
    """Compute CER/WER metrics grouped by speaker_id."""
    grouped: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for rec in records:
        spk = str(rec[speaker_key])
        grouped[spk][0].append(str(rec[ref_key]))
        grouped[spk][1].append(str(rec[hyp_key]))

    breakdown: list[dict[str, Any]] = []
    for spk in sorted(grouped):
        refs, hyps = grouped[spk]
        summary = compute_error_metrics(refs, hyps).to_dict()
        summary["speaker_id"] = spk
        breakdown.append(summary)
    return breakdown


GRID_SLOTS: tuple[str, ...] = (
    "Command",
    "Color",
    "Preposition",
    "Letter",
    "Digit",
    "Adverb",
)


def compute_word_slot_accuracy(
    references: Sequence[str],
    hypotheses: Sequence[str],
    slot_names: Sequence[str] = GRID_SLOTS,
) -> list[dict[str, Any]]:
    """Compute word-position exact accuracy for structured utterances (e.g. 6-slot GRID)."""
    n_slots = len(slot_names)
    hits = [0] * n_slots
    totals = [0] * n_slots

    for ref, hyp in zip(references, hypotheses):
        ref_words = _normalize_for_eval(ref).split()
        hyp_words = _normalize_for_eval(hyp).split()
        for idx in range(min(n_slots, len(ref_words))):
            totals[idx] += 1
            if idx < len(hyp_words) and hyp_words[idx] == ref_words[idx]:
                hits[idx] += 1

    rows: list[dict[str, Any]] = []
    for name, hit, total in zip(slot_names, hits, totals):
        rows.append(
            {
                "slot": name,
                "correct": hit,
                "total": total,
                "accuracy": float(hit / total) if total > 0 else 0.0,
            }
        )
    return rows
