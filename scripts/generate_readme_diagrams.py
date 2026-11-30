"""Generate verified diagram-design HTML and SVG artifacts from real training and evaluation metrics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT / "src"))

from lipread.metrics import compute_word_slot_accuracy


def _round_nice_ceil(max_val: float) -> float:
    if max_val <= 10:
        return 10.0
    if max_val <= 25:
        return 25.0
    if max_val <= 50:
        return 50.0
    if max_val <= 100:
        return 100.0
    step = 20.0
    return math.ceil(max_val / step) * step


def _sample_points(history: list[dict[str, Any]], max_points: int = 12) -> list[dict[str, Any]]:
    if len(history) <= max_points:
        return history
    step = (len(history) - 1) / (max_points - 1)
    indices = sorted({round(i * step) for i in range(max_points)})
    return [history[i] for i in indices]


def generate_training_curves_html(
    history: list[dict[str, Any]],
    out_html: Path,
    run_name: str,
) -> None:
    pts = _sample_points(history, max_points=12)
    if len(pts) < 2:
        raise ValueError("Need at least 2 epochs in history.json to render training line chart.")

    cer_vals = [h["val_cer"] * 100.0 for h in pts]
    wer_vals = [h["val_wer"] * 100.0 for h in pts]
    y_max = _round_nice_ceil(max(max(cer_vals), max(wer_vals), 10.0))

    # Plot coordinates: x 80..920 (within 1000x500), y 420 (0%) -> 40 (y_max%)
    x_left, x_right = 80.0, 920.0
    y_bot, y_top = 420.0, 40.0
    xs = [
        x_left + i * (x_right - x_left) / max(1, len(pts) - 1)
        for i in range(len(pts))
    ]

    def _to_y(val: float) -> float:
        clamped = max(0.0, min(y_max, val))
        return y_bot - (clamped / y_max) * (y_bot - y_top)

    cer_coords = [(xs[i], _to_y(cer_vals[i])) for i in range(len(pts))]
    wer_coords = [(xs[i], _to_y(wer_vals[i])) for i in range(len(pts))]
    cer_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in cer_coords)
    wer_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in wer_coords)
    area_poly = f"{wer_poly} {xs[-1]:.1f},{y_bot:.1f} {xs[0]:.1f},{y_bot:.1f}"

    grid_lines: list[str] = []
    y_labels: list[str] = []
    for k in range(1, 6):
        val = (y_max / 5.0) * k
        yy = _to_y(val)
        grid_lines.append(
            f'<line x1="80" y1="{yy:.1f}" x2="960" y2="{yy:.1f}" stroke="rgba(45,49,66,0.08)" stroke-width="0.8"/>'
        )
        y_labels.append(
            f'<text x="72" y="{yy + 4:.1f}" fill="#4f5d75" font-size="8" font-family="\'Geist Mono\', monospace" text-anchor="end">{val:.0f}%</text>'
        )

    dots_svg = "\n      ".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#bf4520"/>'
        for x, y in wer_coords
    )
    cer_dots_svg = "\n      ".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#7c8f6f"/>'
        for x, y in cer_coords
    )
    best_i = min(range(len(pts)), key=lambda idx: cer_vals[idx])
    best_x, best_cer_y = cer_coords[best_i]
    best_ep = pts[best_i]["epoch"]
    best_cer_val = cer_vals[best_i]
    # Place callout cleanly below/above CER dot away from axis boundaries
    callout_y = min(404.0, best_cer_y + 24.0)
    callout_x = max(145.0, min(845.0, best_x))
    best_marker_svg = (
        f'<line x1="{best_x:.1f}" y1="40" x2="{best_x:.1f}" y2="420" stroke="rgba(191,69,32,0.35)" stroke-width="1" stroke-dasharray="4,3"/>'
        f'<circle cx="{best_x:.1f}" cy="{best_cer_y:.1f}" r="5.5" fill="#f5f5f5" stroke="#bf4520" stroke-width="1.8"/>'
        f'<rect x="{callout_x - 56:.1f}" y="{callout_y - 11:.1f}" width="112" height="16" rx="3" fill="#f5f5f5" stroke="rgba(191,69,32,0.40)" stroke-width="0.8"/>'
        f'<text x="{callout_x:.1f}" y="{callout_y:.1f}" fill="#bf4520" font-size="8.5" font-weight="600" font-family="\'Geist Mono\', monospace" text-anchor="middle">BEST E{best_ep} · {best_cer_val:.1f}% CER</text>'
    )
    x_labels_svg = "\n      ".join(
        f'<text x="{xs[i]:.1f}" y="440" fill="#4f5d75" font-size="9" font-family="\'Geist Mono\', monospace" text-anchor="middle">E{pts[i]["epoch"]}</text>'
        for i in range(len(pts))
    )

    best_wer = min(wer_vals)
    best_cer = min(cer_vals)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Unseen Validation Error · {run_name}</title>
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    :root {{ --color-paper:#f5f5f5; --color-ink:#2d3142; --color-muted:#4f5d75; --color-accent:#bf4520; --font-sans:'Geist',system-ui,sans-serif; --font-serif:'Instrument Serif',serif; --font-mono:'Geist Mono',ui-monospace,monospace; }}
    body {{ font-family: var(--font-sans); background: var(--color-paper); color: var(--color-ink); min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 3rem 2rem; }}
    .frame {{ max-width: 1000px; width: 100%; }}
    .diagram-container {{ width: 100%; overflow-x: auto; }}
    .eyebrow {{ font-family: var(--font-mono); font-size: 0.66rem; font-weight: 500; letter-spacing: 0.18em; text-transform: uppercase; color: var(--color-muted); margin-bottom: 0.5rem; }}
    h1 {{ font-family: var(--font-serif); font-size: clamp(1.5rem, 2.4vw + 0.75rem, 2rem); font-weight: 400; letter-spacing: -0.02em; line-height: 1.15; margin-bottom: 1.5rem; }}
    svg {{ width: 100%; min-width: 1000px; display: block; }}
    @media print {{ .diagram-container {{ overflow-x: visible; }} svg {{ min-width: 0; }} }}
  </style>
</head>
<body>
  <div class="frame">
    <p class="eyebrow">Training Convergence · {run_name}</p>
    <h1>Unseen-Speaker Validation Error · Best WER {best_wer:.1f}% / CER {best_cer:.1f}%</h1>
    <div class="diagram-container">
      <svg viewBox="0 0 1000 520" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="training-curves-title training-curves-desc">
        <title id="training-curves-title">Unseen-Speaker Validation Error Across Epochs</title>
        <desc id="training-curves-desc">Line chart of validation word error rate and character error rate on unseen speakers across training epochs.</desc>
        <rect width="100%" height="100%" fill="#f5f5f5"/>

        <text transform="rotate(-90 24 230)" x="24" y="230" fill="#4f5d75" font-size="7" font-family="'Geist Mono', monospace" letter-spacing="0.14em" text-anchor="middle">ERROR RATE (%)</text>

        {''.join(grid_lines)}
        <line x1="80" y1="40" x2="80" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
        <line x1="80" y1="420" x2="960" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
        <text x="72" y="424" fill="#4f5d75" font-size="8" font-family="'Geist Mono', monospace" text-anchor="end">0%</text>
        {''.join(y_labels)}

        <polyline points="{cer_poly}" fill="none" stroke="#7c8f6f" stroke-width="1.4" stroke-linejoin="round"/>
        {cer_dots_svg}
        <polygon points="{area_poly}" fill="rgba(191,69,32,0.06)"/>
        <polyline points="{wer_poly}" fill="none" stroke="#bf4520" stroke-width="1.8" stroke-linejoin="round"/>
        {dots_svg}
        {best_marker_svg}

        {x_labels_svg}

        <line x1="40" y1="462" x2="960" y2="462" stroke="rgba(45,49,66,0.10)" stroke-width="0.8"/>
        <text x="40" y="478" fill="#4f5d75" font-size="8" font-family="'Geist Mono', monospace" letter-spacing="0.18em">LEGEND</text>

        <line x1="40" y1="496" x2="64" y2="496" stroke="#bf4520" stroke-width="1.8"/>
        <circle cx="52" cy="496" r="4" fill="#bf4520"/>
        <text x="72" y="500" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Unseen Val WER (%) · focal</text>

        <line x1="260" y1="496" x2="284" y2="496" stroke="#7c8f6f" stroke-width="1.4"/>
        <text x="292" y="500" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Unseen Val CER (%)</text>
      </svg>
    </div>
  </div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def generate_unseen_evaluation_html(
    metrics: dict[str, Any],
    out_html: Path,
    val_metrics: dict[str, Any] | None = None,
) -> None:
    g = metrics["greedy"]
    b = metrics["beam_search"]
    test_speakers = ", ".join(metrics.get("evaluated_speakers", []))
    n_samples = metrics.get("num_samples", 0)
    y_bot, y_top = 420.0, 40.0

    def _to_y(val: float, y_max: float) -> float:
        return y_bot - (max(0.0, min(y_max, val)) / y_max) * (y_bot - y_top)

    if val_metrics is not None:
        vg = val_metrics["greedy"]
        vb = val_metrics["beam_search"]
        val_speakers = ", ".join(val_metrics.get("evaluated_speakers", []))
        groups = [
            {"label": "Greedy CER", "val": vg["cer"] * 100.0, "test": g["cer"] * 100.0, "focal": False},
            {"label": "Beam CER", "val": vb["cer"] * 100.0, "test": b["cer"] * 100.0, "focal": True},
            {"label": "Greedy WER", "val": vg["wer"] * 100.0, "test": g["wer"] * 100.0, "focal": False},
            {"label": "Beam WER", "val": vb["wer"] * 100.0, "test": b["wer"] * 100.0, "focal": False},
        ]
        all_vals = [grp["val"] for grp in groups] + [grp["test"] for grp in groups] + [10.0]
        y_max = _round_nice_ceil(max(all_vals))
        bars_svg: list[str] = []
        x_labels: list[str] = []
        bar_w = 70
        pair_gap = 12
        pitch = 212
        start_x = 132
        for i, grp in enumerate(groups):
            gx = start_x + i * pitch
            # Val bar (left, Sage)
            vy = _to_y(grp["val"], y_max)
            vh = max(4.0, y_bot - vy)
            vdraw = y_bot - vh
            vcx = gx + bar_w / 2
            bars_svg.append(
                f'<rect x="{gx}" y="{vdraw:.1f}" width="{bar_w}" height="{vh:.1f}" fill="#f5f5f5"/>'
                f'<rect x="{gx}" y="{vdraw:.1f}" width="{bar_w}" height="{vh:.1f}" fill="rgba(124,143,111,0.16)" stroke="#7c8f6f" stroke-width="1"/>'
                f'<text x="{vcx:.1f}" y="{vdraw - 8:.1f}" fill="#4f5d75" font-size="8.5" font-family="\'Geist Mono\', monospace" text-anchor="middle">{grp["val"]:.1f}%</text>'
            )
            # Test bar (right, Coral focal or Slate)
            tx = gx + bar_w + pair_gap
            ty = _to_y(grp["test"], y_max)
            th = max(4.0, y_bot - ty)
            tdraw = y_bot - th
            tcx = tx + bar_w / 2
            if grp["focal"]:
                t_fill, t_stroke, t_txt, weight = "rgba(191,69,32,0.14)", "#bf4520", "#bf4520", ' font-weight="600"'
            else:
                t_fill, t_stroke, t_txt, weight = "rgba(79,93,117,0.16)", "#4f5d75", "#2d3142", ""
            bars_svg.append(
                f'<rect x="{tx}" y="{tdraw:.1f}" width="{bar_w}" height="{th:.1f}" fill="#f5f5f5"/>'
                f'<rect x="{tx}" y="{tdraw:.1f}" width="{bar_w}" height="{th:.1f}" fill="{t_fill}" stroke="{t_stroke}" stroke-width="1"/>'
                f'<text x="{tcx:.1f}" y="{tdraw - 8:.1f}" fill="{t_txt}" font-size="8.5" font-family="\'Geist Mono\', monospace" text-anchor="middle"{weight}>{grp["test"]:.1f}%</text>'
            )
            group_cx = gx + bar_w + pair_gap / 2
            x_labels.append(
                f'<text x="{group_cx:.1f}" y="440" fill="{t_txt if grp["focal"] else "#2d3142"}" font-size="11" font-weight="600" font-family="\'Geist\', sans-serif" text-anchor="middle">{grp["label"]}</text>'
            )
        eyebrow = f"Unseen-Speaker Benchmark · Val {val_speakers} vs Test {test_speakers} ({n_samples} clips each)"
        headline = f"Val &amp; Test Generalization · Test Beam CER {b['cer']*100:.2f}% · Beam WER {b['wer']*100:.2f}%"
        legend_svg = f"""
        <rect x="40" y="490" width="14" height="10" rx="2" fill="rgba(124,143,111,0.16)" stroke="#7c8f6f" stroke-width="1"/>
        <text x="60" y="498" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Validation ({val_speakers})</text>
        <rect x="200" y="490" width="14" height="10" rx="2" fill="rgba(79,93,117,0.16)" stroke="#4f5d75" stroke-width="1"/>
        <text x="220" y="498" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Test ({test_speakers})</text>
        <rect x="340" y="490" width="14" height="10" rx="2" fill="rgba(191,69,32,0.14)" stroke="#bf4520" stroke-width="1"/>
        <text x="360" y="498" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Focal Primary (Test Beam CER) · Char Edits S={b.get('char_substitutions', 0)} D={b.get('char_deletions', 0)} I={b.get('char_insertions', 0)}</text>
        """
    else:
        bars = [
            {"label": "Greedy CER", "val": g["cer"] * 100.0, "focal": False},
            {"label": "Beam CER", "val": b["cer"] * 100.0, "focal": True},
            {"label": "Greedy WER", "val": g["wer"] * 100.0, "focal": False},
            {"label": "Beam WER", "val": b["wer"] * 100.0, "focal": False},
            {"label": "Beam Exact Match", "val": b["exact_match_rate"] * 100.0, "focal": False},
        ]
        y_max = _round_nice_ceil(max([bar["val"] for bar in bars] + [10.0]))
        bar_w = 100
        pitch = 172
        start_x = 120
        bars_svg = []
        x_labels = []
        for i, bar in enumerate(bars):
            bx = start_x + i * pitch
            by = _to_y(bar["val"], y_max)
            bh = max(4.0, y_bot - by)
            by_draw = y_bot - bh
            cx = bx + bar_w / 2
            if bar["focal"]:
                fill, stroke, txt_fill, weight = "rgba(191,69,32,0.12)", "#bf4520", "#bf4520", ' font-weight="600"'
            else:
                fill, stroke, txt_fill, weight = "rgba(79,93,117,0.15)", "#4f5d75", "#4f5d75", ""
            bars_svg.append(
                f'<rect x="{bx}" y="{by_draw:.1f}" width="{bar_w}" height="{bh:.1f}" fill="#f5f5f5"/>'
                f'<rect x="{bx}" y="{by_draw:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
                f'<text x="{cx:.1f}" y="{by_draw - 8:.1f}" fill="{txt_fill}" font-size="9" font-family="\'Geist Mono\', monospace" text-anchor="middle"{weight}>{bar["val"]:.2f}%</text>'
            )
            x_labels.append(
                f'<text x="{cx:.1f}" y="440" fill="{txt_fill if bar["focal"] else "#2d3142"}" font-size="11" font-weight="600" font-family="\'Geist\', sans-serif" text-anchor="middle">{bar["label"]}</text>'
            )
        eyebrow = f"Unseen-Speaker Benchmark · {test_speakers} ({n_samples} clips)"
        headline = f"Test Metrics · Beam CER {b['cer']*100:.2f}% · Beam WER {b['wer']*100:.2f}%"
        legend_svg = """
        <rect x="40" y="490" width="14" height="10" rx="2" fill="rgba(191,69,32,0.12)" stroke="#bf4520" stroke-width="1"/>
        <text x="60" y="498" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Primary Metric (Beam CER)</text>
        <rect x="240" y="490" width="14" height="10" rx="2" fill="rgba(79,93,117,0.15)" stroke="#4f5d75" stroke-width="1"/>
        <text x="260" y="498" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Comparison Metrics</text>
        """

    grid_lines: list[str] = []
    y_labels: list[str] = []
    for k in range(1, 6):
        v = (y_max / 5.0) * k
        yy = _to_y(v, y_max)
        grid_lines.append(
            f'<line x1="80" y1="{yy:.1f}" x2="960" y2="{yy:.1f}" stroke="rgba(45,49,66,0.08)" stroke-width="0.8"/>'
        )
        y_labels.append(
            f'<text x="72" y="{yy + 4:.1f}" fill="#4f5d75" font-size="8" font-family="\'Geist Mono\', monospace" text-anchor="end">{v:.0f}%</text>'
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Unseen Speaker Evaluation · {test_speakers}</title>
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    :root {{ --color-paper:#f5f5f5; --color-ink:#2d3142; --color-muted:#4f5d75; --color-accent:#bf4520; --font-sans:'Geist',system-ui,sans-serif; --font-serif:'Instrument Serif',serif; --font-mono:'Geist Mono',ui-monospace,monospace; }}
    body {{ font-family: var(--font-sans); background: var(--color-paper); color: var(--color-ink); min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 3rem 2rem; }}
    .frame {{ max-width: 1000px; width: 100%; }}
    .diagram-container {{ width: 100%; overflow-x: auto; }}
    .eyebrow {{ font-family: var(--font-mono); font-size: 0.66rem; font-weight: 500; letter-spacing: 0.18em; text-transform: uppercase; color: var(--color-muted); margin-bottom: 0.5rem; }}
    h1 {{ font-family: var(--font-serif); font-size: clamp(1.5rem, 2.4vw + 0.75rem, 2rem); font-weight: 400; letter-spacing: -0.02em; line-height: 1.15; margin-bottom: 1.5rem; }}
    svg {{ width: 100%; min-width: 1000px; display: block; }}
    @media print {{ .diagram-container {{ overflow-x: visible; }} svg {{ min-width: 0; }} }}
  </style>
</head>
<body>
  <div class="frame">
    <p class="eyebrow">{eyebrow}</p>
    <h1>{headline}</h1>
    <div class="diagram-container">
      <svg viewBox="0 0 1000 520" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="unseen-eval-title unseen-eval-desc">
        <title id="unseen-eval-title">Unseen-Speaker Lip Reading Evaluation Metrics</title>
        <desc id="unseen-eval-desc">Column chart comparing Greedy CTC and Prefix Beam Search CER and WER on held-out unseen speaker utterances.</desc>
        <rect width="100%" height="100%" fill="#f5f5f5"/>

        <text transform="rotate(-90 24 230)" x="24" y="230" fill="#4f5d75" font-size="7" font-family="'Geist Mono', monospace" letter-spacing="0.14em" text-anchor="middle">RATE (%)</text>

        {''.join(grid_lines)}
        <line x1="80" y1="40" x2="80" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
        <line x1="80" y1="420" x2="960" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
        <text x="72" y="424" fill="#4f5d75" font-size="8" font-family="'Geist Mono', monospace" text-anchor="end">0%</text>
        {''.join(y_labels)}

        {''.join(bars_svg)}
        {''.join(x_labels)}

        <line x1="40" y1="462" x2="960" y2="462" stroke="rgba(45,49,66,0.10)" stroke-width="0.8"/>
        <text x="40" y="478" fill="#4f5d75" font-size="8" font-family="'Geist Mono', monospace" letter-spacing="0.18em">LEGEND</text>

        {legend_svg}
      </svg>
    </div>
  </div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def _wrap_chart_html(
    *,
    title: str,
    eyebrow: str,
    headline: str,
    svg_id_prefix: str,
    svg_title: str,
    svg_desc: str,
    svg_body: str,
    viewbox_h: int = 520,
) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    :root {{ --color-paper:#f5f5f5; --color-ink:#2d3142; --color-muted:#4f5d75; --color-accent:#bf4520; --font-sans:'Geist',system-ui,sans-serif; --font-serif:'Instrument Serif',serif; --font-mono:'Geist Mono',ui-monospace,monospace; }}
    body {{ font-family: var(--font-sans); background: var(--color-paper); color: var(--color-ink); min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 3rem 2rem; }}
    .frame {{ max-width: 1000px; width: 100%; }}
    .diagram-container {{ width: 100%; overflow-x: auto; }}
    .eyebrow {{ font-family: var(--font-mono); font-size: 0.66rem; font-weight: 500; letter-spacing: 0.18em; text-transform: uppercase; color: var(--color-muted); margin-bottom: 0.5rem; }}
    h1 {{ font-family: var(--font-serif); font-size: clamp(1.5rem, 2.4vw + 0.75rem, 2rem); font-weight: 400; letter-spacing: -0.02em; line-height: 1.15; margin-bottom: 1.5rem; }}
    svg {{ width: 100%; min-width: 1000px; display: block; }}
    @media print {{ .diagram-container {{ overflow-x: visible; }} svg {{ min-width: 0; }} }}
  </style>
</head>
<body>
  <div class="frame">
    <p class="eyebrow">{eyebrow}</p>
    <h1>{headline}</h1>
    <div class="diagram-container">
      <svg viewBox="0 0 1000 {viewbox_h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="{svg_id_prefix}-title {svg_id_prefix}-desc">
        <title id="{svg_id_prefix}-title">{svg_title}</title>
        <desc id="{svg_id_prefix}-desc">{svg_desc}</desc>
        <rect width="100%" height="100%" fill="#f5f5f5"/>
        {svg_body}
      </svg>
    </div>
  </div>
</body>
</html>
"""


def generate_edit_breakdown_html(metrics: dict[str, Any], out_html: Path) -> None:
    b = metrics["beam_search"]
    speakers = ", ".join(metrics.get("evaluated_speakers", []))
    c_sub, c_del, c_ins = b["char_substitutions"], b["char_deletions"], b["char_insertions"]
    w_sub, w_del, w_ins = b["word_substitutions"], b["word_deletions"], b["word_insertions"]
    c_tot = max(1, c_sub + c_del + c_ins)
    w_tot = max(1, w_sub + w_del + w_ins)

    # Stacked horizontal bars: x=180..920 (width=740)
    bar_x0, bar_total_w = 180.0, 740.0
    rows_spec = [
        ("Char Edits", 140.0, [(c_sub, c_sub / c_tot, "#bf4520", "rgba(191,69,32,0.14)", "S"),
                               (c_del, c_del / c_tot, "#4f5d75", "rgba(79,93,117,0.15)", "D"),
                               (c_ins, c_ins / c_tot, "#7c8f6f", "rgba(124,143,111,0.18)", "I")]),
        ("Word Edits", 240.0, [(w_sub, w_sub / w_tot, "#bf4520", "rgba(191,69,32,0.14)", "S"),
                               (w_del, w_del / w_tot, "#4f5d75", "rgba(79,93,117,0.15)", "D"),
                               (w_ins, w_ins / w_tot, "#7c8f6f", "rgba(124,143,111,0.18)", "I")]),
    ]
    bars_svg: list[str] = []
    for label, ry, segs in rows_spec:
        bars_svg.append(
            f'<text x="166" y="{ry + 28:.1f}" fill="#2d3142" font-size="11" font-weight="600" font-family="\'Geist\', sans-serif" text-anchor="end">{label}</text>'
        )
        cur_x = bar_x0
        for count, frac, stroke, fill, tag in segs:
            w = frac * bar_total_w
            if w <= 1.0:
                continue
            bars_svg.append(
                f'<rect x="{cur_x:.1f}" y="{ry:.1f}" width="{w:.1f}" height="46" fill="#f5f5f5"/>'
                f'<rect x="{cur_x:.1f}" y="{ry:.1f}" width="{w:.1f}" height="46" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
            )
            if w >= 92.0:
                cx = cur_x + w / 2.0
                bars_svg.append(
                    f'<text x="{cx:.1f}" y="{ry + 27:.1f}" fill="{stroke}" font-size="9" font-weight="600" font-family="\'Geist Mono\', monospace" text-anchor="middle">{tag}: {count:,} ({frac*100:.1f}%)</text>'
                )
            cur_x += w

    svg_body = f"""
        <line x1="180" y1="104" x2="180" y2="318" stroke="rgba(45,49,66,0.22)" stroke-width="1"/>
        <line x1="180" y1="318" x2="920" y2="318" stroke="rgba(45,49,66,0.22)" stroke-width="1"/>
        <text x="180" y="336" fill="#4f5d75" font-size="8" font-family="'Geist Mono', monospace" text-anchor="middle">0%</text>
        <text x="550" y="336" fill="#4f5d75" font-size="8" font-family="'Geist Mono', monospace" text-anchor="middle">50%</text>
        <text x="920" y="336" fill="#4f5d75" font-size="8" font-family="'Geist Mono', monospace" text-anchor="middle">100%</text>

        {''.join(bars_svg)}

        <line x1="40" y1="378" x2="960" y2="378" stroke="rgba(45,49,66,0.10)" stroke-width="0.8"/>
        <text x="40" y="394" fill="#4f5d75" font-size="8" font-family="'Geist Mono', monospace" letter-spacing="0.18em">LEGEND</text>

        <rect x="40" y="406" width="14" height="10" rx="2" fill="rgba(191,69,32,0.14)" stroke="#bf4520" stroke-width="1"/>
        <text x="60" y="414" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Substitutions ({c_sub:,} char / {w_sub:,} word)</text>

        <rect x="320" y="406" width="14" height="10" rx="2" fill="rgba(79,93,117,0.15)" stroke="#4f5d75" stroke-width="1"/>
        <text x="340" y="414" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Deletions ({c_del:,} char / {w_del:,} word)</text>

        <rect x="580" y="406" width="14" height="10" rx="2" fill="rgba(124,143,111,0.18)" stroke="#7c8f6f" stroke-width="1"/>
        <text x="600" y="414" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Insertions ({c_ins:,} char / {w_ins:,} word)</text>
    """
    html = _wrap_chart_html(
        title=f"Edit Error Breakdown · {speakers}",
        eyebrow=f"Levenshtein Edit Composition · Unseen Test ({speakers})",
        headline=f"Character &amp; Word Edits · {c_tot:,} Char Edits / {w_tot:,} Word Edits",
        svg_id_prefix="edit-breakdown",
        svg_title="Character and Word Edit Composition",
        svg_desc="Horizontal stacked bars showing substitutions, deletions, and insertions on held-out unseen test utterances.",
        svg_body=svg_body,
        viewbox_h=440,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def generate_slot_accuracy_html(preds_csv: Path, out_html: Path, split_label: str = "test · s1") -> None:
    df = pd.read_csv(preds_csv)
    slots = compute_word_slot_accuracy(
        df["reference"].astype(str).tolist(),
        df["beam_prediction"].astype(str).tolist(),
    )
    y_vals = [s["accuracy"] * 100.0 for s in slots]
    y_max = _round_nice_ceil(max(y_vals + [10.0]))
    y_bot, y_top = 420.0, 40.0

    def _to_y(val: float) -> float:
        return y_bot - (max(0.0, min(y_max, val)) / y_max) * (y_bot - y_top)

    grid_lines: list[str] = []
    y_labels: list[str] = []
    for k in range(1, 6):
        v = (y_max / 5.0) * k
        yy = _to_y(v)
        grid_lines.append(
            f'<line x1="80" y1="{yy:.1f}" x2="960" y2="{yy:.1f}" stroke="rgba(45,49,66,0.08)" stroke-width="0.8"/>'
        )
        y_labels.append(
            f'<text x="72" y="{yy + 4:.1f}" fill="#4f5d75" font-size="8" font-family="\'Geist Mono\', monospace" text-anchor="end">{v:.0f}%</text>'
        )

    bar_w, pitch, start_x = 96, 142, 118
    max_acc = max(y_vals)
    bars_svg: list[str] = []
    x_labels: list[str] = []
    for i, slot in enumerate(slots):
        val = slot["accuracy"] * 100.0
        bx = start_x + i * pitch
        by = _to_y(val)
        bh = max(4.0, y_bot - by)
        bdraw = y_bot - bh
        cx = bx + bar_w / 2.0
        is_focal = val > 0 and val == max_acc
        fill = "rgba(191,69,32,0.12)" if is_focal else "rgba(79,93,117,0.15)"
        stroke = "#bf4520" if is_focal else "#4f5d75"
        txt = "#bf4520" if is_focal else "#4f5d75"
        weight = ' font-weight="600"' if is_focal else ""
        bars_svg.append(
            f'<rect x="{bx}" y="{bdraw:.1f}" width="{bar_w}" height="{bh:.1f}" fill="#f5f5f5"/>'
            f'<rect x="{bx}" y="{bdraw:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
            f'<text x="{cx:.1f}" y="{bdraw - 8:.1f}" fill="{txt}" font-size="9" font-family="\'Geist Mono\', monospace" text-anchor="middle"{weight}>{val:.1f}%</text>'
        )
        x_labels.append(
            f'<text x="{cx:.1f}" y="440" fill="{txt if is_focal else "#2d3142"}" font-size="11" font-weight="600" font-family="\'Geist\', sans-serif" text-anchor="middle">{slot["slot"]}</text>'
        )

    svg_body = f"""
        <text transform="rotate(-90 24 230)" x="24" y="230" fill="#4f5d75" font-size="7" font-family="'Geist Mono', monospace" letter-spacing="0.14em" text-anchor="middle">EXACT ACCURACY (%)</text>
        {''.join(grid_lines)}
        <line x1="80" y1="40" x2="80" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
        <line x1="80" y1="420" x2="960" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
        <text x="72" y="424" fill="#4f5d75" font-size="8" font-family="'Geist Mono', monospace" text-anchor="end">0%</text>
        {''.join(y_labels)}
        {''.join(bars_svg)}
        {''.join(x_labels)}

        <line x1="40" y1="462" x2="960" y2="462" stroke="rgba(45,49,66,0.10)" stroke-width="0.8"/>
        <text x="40" y="478" fill="#4f5d75" font-size="8" font-family="'Geist Mono', monospace" letter-spacing="0.18em">LEGEND</text>
        <rect x="40" y="490" width="14" height="10" rx="2" fill="rgba(191,69,32,0.12)" stroke="#bf4520" stroke-width="1"/>
        <text x="60" y="498" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Highest Slot Accuracy</text>
        <rect x="240" y="490" width="14" height="10" rx="2" fill="rgba(79,93,117,0.15)" stroke="#4f5d75" stroke-width="1"/>
        <text x="260" y="498" fill="#4f5d75" font-size="8.5" font-family="'Geist', sans-serif">Other Grammar Positions</text>
    """
    html = _wrap_chart_html(
        title=f"Sentence Slot Accuracy · {split_label}",
        eyebrow=f"GRID 6-Slot Structural Analysis · {split_label} ({len(df)} clips)",
        headline=f"Word Accuracy by Grammatical Position · Peak {max_acc:.1f}%",
        svg_id_prefix="slot-accuracy",
        svg_title="GRID Grammar Slot Recognition Accuracy",
        svg_desc="Exact word match rate across the six GRID sentence slots on unseen test predictions.",
        svg_body=svg_body,
        viewbox_h=520,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def validate_and_export(html_path: Path, svg_path: Path, skill_dir: Path) -> None:
    self_check = skill_dir / "scripts" / "self_check.py"
    verify_geom = skill_dir / "scripts" / "verify_geometry.py"
    export_svg = skill_dir / "scripts" / "export_svg.py"
    if self_check.exists() and verify_geom.exists() and export_svg.exists():
        subprocess.run([sys.executable, str(self_check), str(html_path)], check=True)
        subprocess.run([sys.executable, str(verify_geom), str(html_path)], check=True)
        subprocess.run([sys.executable, str(export_svg), str(html_path), str(svg_path)], check=True)
        return

    # Pure-Python SVG extraction fallback when optional skill package is not installed
    raw_html = html_path.read_text(encoding="utf-8")
    start = raw_html.find("<svg ")
    end = raw_html.find("</svg>", start)
    if start == -1 or end == -1:
        raise ValueError(f"Could not extract <svg> from {html_path}")
    svg_body = '<?xml version="1.0" encoding="UTF-8"?>\n' + raw_html[start : end + len("</svg>")]
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg_body, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation SVG/HTML diagrams for README.")
    parser.add_argument("--run-dir", type=str, required=True, help="Completed run directory under runs/.")
    parser.add_argument("--out-dir", type=str, default="docs/diagrams", help="Output diagram directory.")
    args = parser.parse_args()

    proj_root = Path(__file__).resolve().parents[1]
    skill_dir = proj_root / ".agents" / "skills" / "diagram-design"
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)

    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    val_path = run_dir / "val_metrics.json"
    val_metrics = (
        json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else None
    )

    curves_html = out_dir / "training_curves.html"
    curves_svg = out_dir / "training_curves.svg"
    generate_training_curves_html(history, curves_html, run_name=run_dir.name)
    validate_and_export(curves_html, curves_svg, skill_dir)

    eval_html = out_dir / "unseen_evaluation.html"
    eval_svg = out_dir / "unseen_evaluation.svg"
    generate_unseen_evaluation_html(metrics, eval_html, val_metrics=val_metrics)
    validate_and_export(eval_html, eval_svg, skill_dir)

    if "char_substitutions" in metrics.get("beam_search", {}):
        edit_html = out_dir / "edit_breakdown.html"
        edit_svg = out_dir / "edit_breakdown.svg"
        generate_edit_breakdown_html(metrics, edit_html)
        validate_and_export(edit_html, edit_svg, skill_dir)

    preds_csv = run_dir / "test_predictions.csv"
    if preds_csv.exists():
        slot_html = out_dir / "slot_accuracy.html"
        slot_svg = out_dir / "slot_accuracy.svg"
        spk_str = ", ".join(metrics.get("evaluated_speakers", ["s1"]))
        generate_slot_accuracy_html(preds_csv, slot_html, split_label=f"test · {spk_str}")
        validate_and_export(slot_html, slot_svg, skill_dir)

    print("Generated and verified diagrams in", out_dir)


if __name__ == "__main__":
    main()
