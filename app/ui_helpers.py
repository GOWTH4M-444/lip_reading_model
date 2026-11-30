"""Helper rendering utilities for the LipRead Streamlit application."""

from __future__ import annotations

import html
import io
import json
from pathlib import Path
from typing import Any, Sequence
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lipread.metrics import compute_word_slot_accuracy, levenshtein_trace
from lipread.vocab import DEFAULT_VOCAB

THEMES: dict[str, dict[str, str]] = {
    "Light": {
        "bg": "#f5f5f5",
        "surface": "#ffffff",
        "surface_alt": "#eef0f4",
        "sidebar_bg": "#ffffff",
        "ink": "#2d3142",
        "muted": "#4f5d75",
        "accent": "#bf4520",
        "sage": "#7c8f6f",
        "border": "rgba(45, 49, 66, 0.12)",
        "grid": "rgba(45, 49, 66, 0.08)",
        "axis": "rgba(45, 49, 66, 0.22)",
        "badge_bg": "rgba(191, 69, 32, 0.10)",
        "badge_border": "rgba(191, 69, 32, 0.28)",
        "muted_badge_bg": "rgba(79, 93, 117, 0.08)",
        "muted_badge_border": "rgba(79, 93, 117, 0.22)",
        "diff_match_bg": "rgba(124, 143, 111, 0.16)",
        "diff_miss_bg": "rgba(191, 69, 32, 0.12)",
        "code_bg": "#f1f3f6",
        "heatmap_zero": "#f5f5f5",
        "heatmap_low": "#c5cbd8",
    },
    "Dark": {
        "bg": "#0e1117",
        "surface": "#161b24",
        "surface_alt": "#1e2532",
        "sidebar_bg": "#121721",
        "ink": "#f1f5f9",
        "muted": "#94a3b8",
        "accent": "#f06538",
        "sage": "#8fb37d",
        "border": "rgba(255, 255, 255, 0.11)",
        "grid": "rgba(255, 255, 255, 0.08)",
        "axis": "rgba(255, 255, 255, 0.22)",
        "badge_bg": "rgba(240, 101, 56, 0.16)",
        "badge_border": "rgba(240, 101, 56, 0.42)",
        "muted_badge_bg": "rgba(148, 163, 184, 0.12)",
        "muted_badge_border": "rgba(148, 163, 184, 0.28)",
        "diff_match_bg": "rgba(143, 179, 125, 0.20)",
        "diff_miss_bg": "rgba(240, 101, 56, 0.20)",
        "code_bg": "#1c2330",
        "heatmap_zero": "#161b24",
        "heatmap_low": "#2d3748",
    },
}


def get_theme_tokens(theme: str = "Light") -> dict[str, str]:
    """Return design tokens for 'Light' or 'Dark' UI theme."""
    return THEMES.get(theme, THEMES["Light"])


def frames_to_gif_bytes(frames_rgb: Sequence[np.ndarray], fps: float = 25.0) -> bytes:
    """Encode a list of RGB uint8 numpy frames into an in-memory animated GIF."""
    if not frames_rgb:
        return b""
    duration_ms = max(20, int(round(1000.0 / max(1.0, fps))))
    pil_frames = [Image.fromarray(np.asarray(f, dtype=np.uint8)) for f in frames_rgb]
    buf = io.BytesIO()
    pil_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return buf.getvalue()


def build_filmstrip(
    frames_rgb: Sequence[np.ndarray],
    max_panels: int = 12,
    panel_height: int = 90,
    frame_labels: Sequence[str] | None = None,
    frame_confidences: Sequence[float] | None = None,
) -> np.ndarray | None:
    """Concatenate evenly sampled frames into an optional CTC-annotated filmstrip image."""
    n = len(frames_rgb)
    if n == 0:
        return None
    count = min(n, max_panels)
    indices = np.linspace(0, n - 1, num=count, dtype=int)
    panels: list[np.ndarray] = []
    for idx in indices:
        img = Image.fromarray(np.asarray(frames_rgb[idx], dtype=np.uint8))
        w, h = img.size
        new_w = max(1, int(round(w * (panel_height / max(1, h)))))
        resized = img.resize((new_w, panel_height), Image.Resampling.BILINEAR)
        if frame_labels is not None and idx < len(frame_labels):
            draw = ImageDraw.Draw(resized)
            raw_lbl = frame_labels[idx]
            tok = "-" if raw_lbl == "<blank>" else ("_" if raw_lbl == " " else raw_lbl)
            conf_str = (
                f" {frame_confidences[idx] * 100:.0f}%"
                if frame_confidences is not None and idx < len(frame_confidences)
                else ""
            )
            tag = f"F{int(idx)}:{tok}{conf_str}"
            draw.rectangle([(0, panel_height - 15), (new_w, panel_height)], fill=(22, 27, 36))
            draw.text((4, panel_height - 13), tag, fill=(241, 245, 249))
        panels.append(np.asarray(resized, dtype=np.uint8))
    sep = np.full((panel_height, 3, 3), 210, dtype=np.uint8)
    stitched: list[np.ndarray] = []
    for i, p in enumerate(panels):
        if i > 0:
            stitched.append(sep)
        stitched.append(p)
    return np.concatenate(stitched, axis=1)


def build_confidence_motion_figure(
    frame_confidences: Sequence[float],
    frame_labels: Sequence[str],
    mouth_frames: Sequence[np.ndarray] | None = None,
    theme: str = "Light",
) -> go.Figure:
    """Plot per-frame CTC token confidence alongside mouth-motion activity and letter peaks."""
    t = get_theme_tokens(theme)
    n = len(frame_confidences)
    xs = list(range(n))
    confs_pct = [c * 100.0 for c in frame_confidences]

    fig = go.Figure()
    if mouth_frames and len(mouth_frames) >= 2:
        arr = np.asarray(mouth_frames[:n], dtype=np.float32)
        diffs = np.zeros(len(arr), dtype=np.float32)
        diffs[1:] = np.mean(np.abs(arr[1:] - arr[:-1]), axis=(1, 2, 3))
        max_d = float(diffs.max()) if diffs.max() > 1e-6 else 1.0
        motion_pct = (diffs / max_d * 100.0).tolist()
        fig.add_trace(
            go.Scatter(
                x=list(range(len(motion_pct))),
                y=motion_pct,
                mode="lines",
                name="Normalized Lip Motion (%)",
                fill="tozeroy",
                fillcolor=t["diff_match_bg"],
                line=dict(color=t["sage"], width=1.6),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=confs_pct,
            mode="lines+markers",
            name="CTC Token Confidence (%)",
            line=dict(color=t["accent"], width=2.2),
            marker=dict(size=5),
        )
    )

    # Mark active non-blank token peaks without visual crowding
    peak_x: list[int] = []
    peak_y: list[float] = []
    peak_text: list[str] = []
    i = 0
    while i < min(len(frame_labels), len(confs_pct)):
        lbl = frame_labels[i]
        if lbl == "<blank>":
            i += 1
            continue
        j = i
        while j + 1 < len(frame_labels) and frame_labels[j + 1] == lbl:
            j += 1
        best_idx = max(range(i, j + 1), key=lambda k: confs_pct[k])
        peak_x.append(best_idx)
        peak_y.append(min(106.0, confs_pct[best_idx] + 5.0))
        peak_text.append("␣" if lbl == " " else lbl)
        i = j + 1

    if peak_x:
        fig.add_trace(
            go.Scatter(
                x=peak_x,
                y=peak_y,
                mode="text",
                name="Decoded Chars",
                text=peak_text,
                textfont=dict(color=t["ink"], size=11),
                showlegend=False,
            )
        )

    _apply_editorial_layout(
        fig,
        title="Frame-Level Lip Motion & CTC Token Confidence",
        height=320,
        theme=theme,
    )
    fig.update_layout(yaxis_range=[0, 114])
    fig.update_xaxes(title_text="Video Frame Index (t)")
    fig.update_yaxes(title_text="Confidence / Relative Motion (%)")
    return fig


def _apply_editorial_layout(
    fig: go.Figure, *, title: str, height: int, theme: str = "Light"
) -> go.Figure:
    t = get_theme_tokens(theme)
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=t["ink"]), x=0.01),
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        font=dict(color=t["ink"], size=12),
        height=height,
        margin=dict(l=48, r=24, t=54, b=44),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color=t["ink"]),
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=t["axis"], tickfont=dict(color=t["muted"]), title_font=dict(color=t["ink"]))
    fig.update_yaxes(gridcolor=t["grid"], linecolor=t["axis"], tickfont=dict(color=t["muted"]), title_font=dict(color=t["ink"]))
    return fig


def build_ctc_heatmap(
    probs_matrix: np.ndarray,
    frame_labels: Sequence[str],
    top_chars_limit: int = 16,
    theme: str = "Light",
) -> go.Figure:
    """Create a Plotly heatmap of CTC character probabilities over video frames."""
    t = get_theme_tokens(theme)
    t_steps, _ = probs_matrix.shape
    max_per_char = probs_matrix.max(axis=0)
    active_indices = sorted(
        set([0] + np.argsort(max_per_char)[-top_chars_limit:].tolist())
    )
    sub_probs = probs_matrix[:, active_indices].T
    y_labels = [
        "<blank>"
        if idx == 0
        else ("<space>" if DEFAULT_VOCAB.idx_to_char[idx] == " " else DEFAULT_VOCAB.idx_to_char[idx])
        for idx in active_indices
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=sub_probs,
            x=list(range(t_steps)),
            y=y_labels,
            colorscale=[
                [0.0, t["heatmap_zero"]],
                [0.35, t["heatmap_low"]],
                [0.7, "#64748b"],
                [1.0, t["accent"]],
            ],
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="P(char)", tickfont=dict(color=t["muted"]), title_font=dict(color=t["ink"])),
            hovertemplate="Frame %{x}<br>Token: %{y}<br>Prob: %{z:.3f}<extra></extra>",
        )
    )
    decoded_strip = " ".join(
        "·" if lbl == "<blank>" else ("␣" if lbl == " " else lbl)
        for lbl in frame_labels
    )
    short_strip = f"{decoded_strip[:84]}{'...' if len(decoded_strip) > 84 else ''}"
    _apply_editorial_layout(
        fig,
        title=f"Frame-Level CTC Alignment ({short_strip})",
        height=370,
        theme=theme,
    )
    fig.update_xaxes(title_text="Video Frame Index (t)")
    fig.update_yaxes(title_text="CTC Token")
    return fig


def build_training_curves_figure(
    history: Sequence[dict[str, Any]], theme: str = "Light"
) -> go.Figure:
    """Plot Train/Val CTC Loss, Unseen CER/WER, and Learning Rate schedule across epochs."""
    t = get_theme_tokens(theme)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_cer = [h["val_cer"] * 100.0 for h in history]
    val_wer = [h["val_wer"] * 100.0 for h in history]
    lrs = [h.get("lr") for h in history]
    has_lr = any(v is not None for v in lrs)

    cols = 3 if has_lr else 2
    titles = (
        ("CTC Loss (Train vs Val)", "Unseen Error Rate (%)", "Learning Rate Schedule")
        if has_lr
        else ("CTC Loss (Train vs Val)", "Unseen Error Rate (%)")
    )
    fig = make_subplots(rows=1, cols=cols, subplot_titles=titles)

    fig.add_trace(
        go.Scatter(x=epochs, y=train_loss, mode="lines+markers", name="Train Loss", line=dict(color=t["muted"], width=2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=val_loss, mode="lines+markers", name="Val Loss", line=dict(color=t["accent"], width=2.4)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=val_cer, mode="lines+markers", name="Val CER (%)", line=dict(color=t["sage"], width=2.2)),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=val_wer, mode="lines+markers", name="Val WER (%)", line=dict(color=t["accent"], width=2.4)),
        row=1,
        col=2,
    )

    if has_lr:
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[float(v or 0.0) * 1e4 for v in lrs],
                mode="lines+markers",
                name="LR (×1e-4)",
                line=dict(color=t["muted"], width=2, dash="dot"),
            ),
            row=1,
            col=3,
        )

    best_entry = min(history, key=lambda h: h.get("val_cer", 1.0))
    best_ep = best_entry["epoch"]
    for col_idx in (1, 2):
        fig.add_vline(
            x=best_ep,
            line_dash="dash",
            line_color=t["accent"],
            line_width=1.2,
            row=1,
            col=col_idx,
        )
    fig.add_annotation(
        x=best_ep,
        y=best_entry["val_cer"] * 100.0,
        text=f"Best E{best_ep} ({best_entry['val_cer']*100:.1f}%)",
        showarrow=True,
        arrowhead=2,
        arrowcolor=t["accent"],
        font=dict(color=t["accent"], size=11),
        row=1,
        col=2,
    )

    _apply_editorial_layout(fig, title="Training Convergence & Schedule", height=370, theme=theme)
    fig.update_annotations(font=dict(color=t["ink"]))
    for c_idx in range(1, cols + 1):
        fig.update_xaxes(title_text="Epoch", row=1, col=c_idx)
    fig.update_yaxes(title_text="CTC Loss", row=1, col=1)
    fig.update_yaxes(title_text="Error Rate (%)", row=1, col=2)
    if has_lr:
        fig.update_yaxes(title_text="LR (×1e-4)", row=1, col=3)
    return fig


def build_multi_run_comparison_figure(
    runs_histories: dict[str, Sequence[dict[str, Any]]], theme: str = "Light"
) -> go.Figure:
    """Overlay validation CER trajectories across multiple training runs."""
    t = get_theme_tokens(theme)
    palette = [t["accent"], t["sage"], t["muted"], "#3b82f6", "#eab308"]
    fig = go.Figure()
    for idx, (run_name, hist) in enumerate(runs_histories.items()):
        if not hist:
            continue
        fig.add_trace(
            go.Scatter(
                x=[h["epoch"] for h in hist],
                y=[h["val_cer"] * 100.0 for h in hist],
                mode="lines+markers",
                name=f"{run_name} Val CER (%)",
                line=dict(color=palette[idx % len(palette)], width=2.2),
            )
        )
    _apply_editorial_layout(fig, title="Multi-Run Unseen Validation CER Comparison", height=330, theme=theme)
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="Validation CER (%)")
    return fig


def build_error_distribution_figure(
    predictions_df: Any, theme: str = "Light"
) -> go.Figure:
    """Plot histogram of per-utterance CER and WER percentages across unseen clips."""
    t = get_theme_tokens(theme)
    fig = go.Figure()
    if "beam_cer" in predictions_df.columns:
        fig.add_trace(
            go.Histogram(
                x=(predictions_df["beam_cer"] * 100.0).tolist(),
                nbinsx=25,
                name="Beam CER (%)",
                marker_color=t["accent"],
                opacity=0.78,
            )
        )
    if "beam_wer" in predictions_df.columns:
        fig.add_trace(
            go.Histogram(
                x=(predictions_df["beam_wer"] * 100.0).tolist(),
                nbinsx=25,
                name="Beam WER (%)",
                marker_color=t["muted"],
                opacity=0.58,
            )
        )
    _apply_editorial_layout(
        fig,
        title="Per-Utterance Error Distribution Across Unseen Clips",
        height=340,
        theme=theme,
    )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Utterance Error Rate (%)")
    fig.update_yaxes(title_text="Clip Count")
    return fig


def build_edit_breakdown_figure(eval_res: dict[str, Any], theme: str = "Light") -> go.Figure:
    """Visualize substitution, deletion, and insertion shares at char and word levels."""
    t = get_theme_tokens(theme)
    b = eval_res["beam_search"]
    char_total = max(1, b["char_substitutions"] + b["char_deletions"] + b["char_insertions"])
    word_total = max(1, b["word_substitutions"] + b["word_deletions"] + b["word_insertions"])

    categories = ["Character Edits", "Word Edits"]
    subs = [b["char_substitutions"] / char_total * 100.0, b["word_substitutions"] / word_total * 100.0]
    dels = [b["char_deletions"] / char_total * 100.0, b["word_deletions"] / word_total * 100.0]
    inss = [b["char_insertions"] / char_total * 100.0, b["word_insertions"] / word_total * 100.0]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Substitutions",
                y=categories,
                x=subs,
                orientation="h",
                marker_color=t["accent"],
                text=[f"S: {b['char_substitutions']} ({subs[0]:.1f}%)", f"S: {b['word_substitutions']} ({subs[1]:.1f}%)"],
                textposition="inside",
            ),
            go.Bar(
                name="Deletions",
                y=categories,
                x=dels,
                orientation="h",
                marker_color=t["muted"],
                text=[f"D: {b['char_deletions']} ({dels[0]:.1f}%)", f"D: {b['word_deletions']} ({dels[1]:.1f}%)"],
                textposition="inside",
            ),
            go.Bar(
                name="Insertions",
                y=categories,
                x=inss,
                orientation="h",
                marker_color=t["sage"],
                text=[f"I: {b['char_insertions']} ({inss[0]:.1f}%)", f"I: {b['word_insertions']} ({inss[1]:.1f}%)"],
                textposition="inside",
            ),
        ]
    )
    _apply_editorial_layout(
        fig,
        title="Beam Search Error Edit Composition (Substitutions · Deletions · Insertions)",
        height=280,
        theme=theme,
    )
    fig.update_layout(barmode="stack", xaxis_range=[0, 100])
    fig.update_xaxes(title_text="Share of Total Edits (%)")
    return fig


def build_slot_accuracy_figure(predictions_df: Any, theme: str = "Light") -> go.Figure:
    """Plot word-level accuracy across the 6 structured GRID sentence slots."""
    t = get_theme_tokens(theme)
    refs = predictions_df["reference"].astype(str).tolist()
    hyps = predictions_df["beam_prediction"].astype(str).tolist()
    slots = compute_word_slot_accuracy(refs, hyps)

    x_labels = [s["slot"] for s in slots]
    y_vals = [s["accuracy"] * 100.0 for s in slots]
    counts = [f"{y:.1f}% ({s['correct']}/{s['total']})" for s, y in zip(slots, y_vals)]

    fig = go.Figure(
        data=[
            go.Bar(
                x=x_labels,
                y=y_vals,
                marker_color=[t["accent"] if v == max(y_vals) else t["muted"] for v in y_vals],
                text=counts,
                textposition="outside",
                textfont=dict(color=t["ink"], size=11),
            )
        ]
    )
    _apply_editorial_layout(
        fig,
        title="Word Recognition Accuracy by Sentence Slot",
        height=340,
        theme=theme,
    )
    fig.update_layout(yaxis_range=[0, max([25.0] + y_vals) * 1.2])
    fig.update_xaxes(title_text="Sentence Slot")
    fig.update_yaxes(title_text="Exact Word Accuracy (%)")
    return fig


def build_val_vs_test_figure(
    val_metrics: dict[str, Any], test_metrics: dict[str, Any], theme: str = "Light"
) -> go.Figure:
    """Compare Greedy & Beam CER/WER side by side across unseen Val and Test speakers."""
    t = get_theme_tokens(theme)
    categories = ["Greedy CER", "Beam CER", "Greedy WER", "Beam WER"]
    val_vals = [
        val_metrics["greedy"]["cer"] * 100.0,
        val_metrics["beam_search"]["cer"] * 100.0,
        val_metrics["greedy"]["wer"] * 100.0,
        val_metrics["beam_search"]["wer"] * 100.0,
    ]
    test_vals = [
        test_metrics["greedy"]["cer"] * 100.0,
        test_metrics["beam_search"]["cer"] * 100.0,
        test_metrics["greedy"]["wer"] * 100.0,
        test_metrics["beam_search"]["wer"] * 100.0,
    ]
    val_spk = ", ".join(val_metrics.get("evaluated_speakers", ["val"]))
    test_spk = ", ".join(test_metrics.get("evaluated_speakers", ["test"]))

    fig = go.Figure(
        data=[
            go.Bar(
                name=f"Val ({val_spk})",
                x=categories,
                y=val_vals,
                marker_color=t["sage"],
                text=[f"{v:.2f}%" for v in val_vals],
                textposition="outside",
                textfont=dict(color=t["ink"]),
            ),
            go.Bar(
                name=f"Test ({test_spk})",
                x=categories,
                y=test_vals,
                marker_color=t["accent"],
                text=[f"{v:.2f}%" for v in test_vals],
                textposition="outside",
                textfont=dict(color=t["ink"]),
            ),
        ]
    )
    _apply_editorial_layout(
        fig,
        title="Unseen-Speaker Generalization: Validation vs Test",
        height=350,
        theme=theme,
    )
    fig.update_layout(barmode="group", yaxis_range=[0, max(val_vals + test_vals + [100.0]) * 1.15])
    fig.update_yaxes(title_text="Error Rate (%)")
    return fig


def tint_svg_for_theme(svg_text: str, theme: str = "Light") -> str:
    """Adapt diagram SVG surface and ink tokens for native Dark mode presentation."""
    if theme != "Dark" or not svg_text:
        return svg_text
    t = get_theme_tokens("Dark")
    replacements = [
        ("#f5f5f5", t["surface"]),
        ("#ffffff", t["surface_alt"]),
        ("#2d3142", t["ink"]),
        ("#4f5d75", t["muted"]),
        ("#5a6580", t["muted"]),
        ("#bf4520", t["accent"]),
        ("#7c8f6f", t["sage"]),
        ("#2e5aa8", "#60a5fa"),
        ("rgba(45,49,66,", "rgba(241,245,249,"),
        ("rgba(79,93,117,", "rgba(148,163,184,"),
        ("rgba(90,101,128,", "rgba(148,163,184,"),
        ("rgba(191,69,32,", "rgba(240,101,56,"),
        ("rgba(46,90,168,", "rgba(96,165,250,"),
    ]
    out = svg_text
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def build_speaker_error_chart(
    per_speaker: Sequence[dict[str, Any]], title: str, theme: str = "Light"
) -> go.Figure:
    """Create grouped bar chart of CER and WER across unseen speakers."""
    t = get_theme_tokens(theme)
    speakers = [row["speaker_id"] for row in per_speaker]
    cers = [row["cer"] * 100.0 for row in per_speaker]
    wers = [row["wer"] * 100.0 for row in per_speaker]

    fig = go.Figure(
        data=[
            go.Bar(
                name="CER (%)",
                x=speakers,
                y=cers,
                marker_color=t["accent"],
                text=[f"{v:.2f}%" for v in cers],
                textposition="outside",
                textfont=dict(color=t["ink"]),
            ),
            go.Bar(
                name="WER (%)",
                x=speakers,
                y=wers,
                marker_color=t["muted"],
                text=[f"{v:.2f}%" for v in wers],
                textposition="outside",
                textfont=dict(color=t["ink"]),
            ),
        ]
    )
    _apply_editorial_layout(fig, title=title, height=350, theme=theme)
    fig.update_layout(barmode="group", yaxis_range=[0, max([105.0] + cers + wers) * 1.12])
    fig.update_xaxes(title_text="Held-Out Unseen Speaker")
    fig.update_yaxes(title_text="Error Rate (%)")
    return fig


def build_word_diff_html(reference: str, hypothesis: str, theme: str = "Light") -> str:
    """Render DP-aligned token pills showing matches, substitutions, insertions, and deletions."""
    t = get_theme_tokens(theme)
    ref_words = reference.lower().strip().split()
    hyp_words = hypothesis.lower().strip().split()
    _, trace = levenshtein_trace(ref_words, hyp_words)
    pills: list[str] = []
    for op, ref_tok, hyp_tok in trace:
        if op == "match":
            bg, border, fg = t["diff_match_bg"], t["sage"], t["ink"]
            label = html.escape(hyp_tok or "")
        elif op == "sub":
            bg, border, fg = t["diff_miss_bg"], t["accent"], t["accent"]
            label = f"{html.escape(hyp_tok or '')} (ref: {html.escape(ref_tok or '')})"
        elif op == "ins":
            bg, border, fg = t["diff_miss_bg"], t["accent"], t["accent"]
            label = f"+{html.escape(hyp_tok or '')}"
        else:  # "del"
            bg, border, fg = t["muted_badge_bg"], t["muted"], t["muted"]
            label = f"[missing: {html.escape(ref_tok or '')}]"
        pills.append(
            f'<span style="display:inline-block;margin:2px 4px 2px 0;padding:3px 9px;'
            f'border-radius:6px;background:{bg};border:1px solid {border};'
            f'color:{fg};font-family:monospace;font-size:0.84rem;">{label}</span>'
        )
    return "".join(pills)


def load_diagram_svg(project_root: Path, filename: str) -> str | None:
    """Read an exported SVG diagram file as UTF-8 text if present."""
    svg_path = project_root / "docs" / "diagrams" / filename
    if not svg_path.exists():
        return None
    return svg_path.read_text(encoding="utf-8")


def check_fastapi_health(base_url: str = "http://127.0.0.1:8000", timeout: float = 0.6) -> dict[str, Any] | None:
    """Probe local FastAPI health endpoint with a short timeout; returns None if offline."""
    req = urllib.request.Request(f"{base_url.rstrip('/')}/health", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    return None
