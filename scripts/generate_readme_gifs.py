"""Generate real unseen-speaker input/output GIFs and animated pipeline storyboard for README."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT / "src"))

from lipread.service import LipReadService

_PAPER = (245, 245, 245)
_CARD = (255, 255, 255)
_STAGE = (22, 27, 36)
_INK = (45, 49, 66)
_MUTED = (79, 93, 117)
_ACCENT = (191, 69, 32)
_SAGE = (102, 128, 90)
_BORDER = (212, 216, 224)

DEFAULT_SAMPLES = [
    "s1/lbak1s",
    "s1/lrar1s",
    "s15/lgak5s",
    "s1/bbaf2n",
]


def _load_font(size: int = 14, *, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf"]
        if mono
        else ["C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _save_gif(frames: Sequence[Image.Image], out_path: Path, duration_ms: int = 80) -> None:
    if not frames:
        raise ValueError("Cannot save empty GIF.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pal_frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames]
    pal_frames[0].save(
        out_path,
        format="GIF",
        save_all=True,
        append_images=pal_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def _collapse_prefix(labels: Sequence[str]) -> str:
    chars: list[str] = []
    prev: str | None = None
    for tok in labels:
        if tok != "<blank>" and tok != prev:
            chars.append(tok)
        prev = tok
    return "".join(chars).strip()


def _render_input_gif(
    sample_id: str,
    res: dict[str, Any],
    out_path: Path,
    frame_indices: Sequence[int],
    duration_ms: int,
) -> None:
    overlay_frames = res["overlay_frames"]
    total = len(overlay_frames)
    f_mono = _load_font(12, bold=True, mono=True)
    f_small = _load_font(11, mono=True)

    w, h = 360, 304
    vid_w, vid_h = 340, 232
    frames_out: list[Image.Image] = []

    for idx in frame_indices:
        canvas = Image.new("RGB", (w, h), _PAPER)
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([(10, 8), (w - 10, 34)], fill=_CARD, outline=_BORDER, width=1)
        draw.text((18, 14), f"SILENT INPUT · {sample_id}", fill=_INK, font=f_mono)
        draw.text((w - 86, 15), "NO AUDIO", fill=_ACCENT, font=f_small)

        raw_img = Image.fromarray(np.asarray(overlay_frames[idx], dtype=np.uint8))
        resized = raw_img.resize((vid_w, vid_h), Image.Resampling.BILINEAR)
        canvas.paste(resized, (10, 42))
        draw.rectangle([(10, 42), (10 + vid_w, 42 + vid_h)], outline=_BORDER, width=1)

        # Progress bar
        bar_y = 282
        frac = (idx + 1) / max(1, total)
        draw.rectangle([(10, bar_y), (w - 86, bar_y + 12)], fill=_CARD, outline=_BORDER)
        draw.rectangle(
            [(11, bar_y + 1), (11 + int((w - 98) * frac), bar_y + 11)],
            fill=_SAGE,
        )
        draw.text((w - 76, bar_y - 1), f"F {idx + 1:02d}/{total}", fill=_INK, font=f_small)
        frames_out.append(canvas)

    _save_gif(frames_out, out_path, duration_ms=duration_ms)


def _render_output_gif(
    sample_id: str,
    res: dict[str, Any],
    out_path: Path,
    frame_indices: Sequence[int],
    duration_ms: int,
) -> None:
    mouth_frames = res["mouth_rgb_frames"]
    labels = res["frame_labels"]
    confs = res["frame_confidences"]
    total = len(mouth_frames)
    reval = res.get("reference_eval") or {}
    beam_text = res.get("beam_text") or "<empty>"
    ref_text = reval.get("reference") or ""
    beam_cer = reval.get("beam_cer", 0.0) * 100.0
    beam_wer = reval.get("beam_wer", 0.0) * 100.0

    f_hdr = _load_font(12, bold=True, mono=True)
    f_lbl = _load_font(11, mono=True)
    f_txt = _load_font(14, bold=True)
    f_sub = _load_font(12)

    w, h = 520, 304
    frames_out: list[Image.Image] = []

    for idx in frame_indices:
        canvas = Image.new("RGB", (w, h), _PAPER)
        draw = ImageDraw.Draw(canvas)

        # Header
        draw.rectangle([(10, 8), (w - 10, 34)], fill=_CARD, outline=_BORDER, width=1)
        draw.text((18, 14), f"OBSERVED OUTPUT · {sample_id}", fill=_INK, font=f_hdr)
        draw.text(
            (w - 188, 15),
            f"CER {beam_cer:.1f}% · WER {beam_wer:.1f}%",
            fill=_ACCENT,
            font=f_lbl,
        )

        # Left stage: stabilized 50x100 mouth ROI upscaled cleanly
        draw.rectangle([(10, 42), (226, 272)], fill=_STAGE, outline=_BORDER, width=1)
        draw.text((20, 50), "MOUTH ROI (50x100 GRAY)", fill=(148, 163, 184), font=f_lbl)
        roi_img = (
            Image.fromarray(np.asarray(mouth_frames[idx], dtype=np.uint8))
            .convert("L")
            .convert("RGB")
            .resize((196, 98), Image.Resampling.BILINEAR)
        )
        canvas.paste(roi_img, (20, 74))

        # Live token & probability meter under mouth ROI
        tok = labels[idx]
        tok_disp = "<blank>" if tok == "<blank>" else ("<space>" if tok == " " else f"'{tok}'")
        conf = confs[idx]
        draw.text((20, 186), f"Frame Token: {tok_disp}", fill=(241, 245, 249), font=f_hdr)
        draw.rectangle([(20, 208), (216, 224)], fill=(34, 42, 56), outline=(71, 85, 105))
        bar_col = _ACCENT if tok != "<blank>" else (100, 116, 139)
        draw.rectangle([(21, 209), (21 + int(194 * conf), 223)], fill=bar_col)
        draw.text((20, 232), f"Confidence: {conf * 100:.1f}%", fill=(148, 163, 184), font=f_lbl)
        draw.text((20, 250), f"t = {idx + 1:02d} / {total}", fill=(148, 163, 184), font=f_lbl)

        # Right panel: live CTC buildup + Beam Search Output + Ground Truth
        rx0, rx1 = 236, w - 10
        # 1. Live greedy prefix stream
        prefix = _collapse_prefix(labels[: idx + 1])
        draw.rectangle([(rx0, 42), (rx1, 108)], fill=_CARD, outline=_BORDER, width=1)
        draw.text((rx0 + 10, 49), "CTC STREAM (LIVE ACCUMULATION)", fill=_MUTED, font=f_lbl)
        draw.text((rx0 + 10, 70), (prefix or "...")[:32], fill=_INK, font=f_sub)

        # 2. Final Observed Beam Prediction card
        draw.rectangle([(rx0, 118), (rx1, 192)], fill=_CARD, outline=_ACCENT, width=2)
        draw.text((rx0 + 10, 126), "BEAM SEARCH OUTPUT (w=10)", fill=_ACCENT, font=f_lbl)
        draw.text((rx0 + 10, 149), beam_text[:28], fill=_INK, font=f_txt)

        # 3. Ground Truth reference card
        draw.rectangle([(rx0, 202), (rx1, 272)], fill=_CARD, outline=_BORDER, width=1)
        draw.text((rx0 + 10, 210), "GROUND TRUTH REFERENCE", fill=_SAGE, font=f_lbl)
        draw.text((rx0 + 10, 233), ref_text[:30], fill=_MUTED, font=f_sub)

        # Bottom timeline strip
        frac = (idx + 1) / max(1, total)
        draw.rectangle([(10, 282), (w - 10, 294)], fill=_CARD, outline=_BORDER)
        draw.rectangle([(11, 283), (11 + int((w - 22) * frac), 293)], fill=_ACCENT)
        frames_out.append(canvas)

    _save_gif(frames_out, out_path, duration_ms=duration_ms)


def _render_hero_animatic(
    sample_id: str,
    res: dict[str, Any],
    out_path: Path,
    frame_indices: Sequence[int],
    duration_ms: int,
) -> None:
    """Render an animatic editorial pipeline banner powered by real inference frames."""
    overlay_frames = res["overlay_frames"]
    mouth_frames = res["mouth_rgb_frames"]
    labels = res["frame_labels"]
    beam_text = res.get("beam_text") or ""
    ref_text = (res.get("reference_eval") or {}).get("reference") or ""

    f_eyebrow = _load_font(11, mono=True)
    f_title = _load_font(18, bold=True)
    f_box = _load_font(13, bold=True)
    f_mono = _load_font(11, mono=True)

    w, h = 960, 276
    frames_out: list[Image.Image] = []
    n_steps = len(frame_indices)

    for step_i, idx in enumerate(frame_indices):
        canvas = Image.new("RGB", (w, h), _PAPER)
        draw = ImageDraw.Draw(canvas)

        # Top editorial header
        draw.text(
            (24, 14),
            "SILENT VIDEO LIP READING · 3D CNN + 2-LAYER BILSTM + CTC LOSS · ZERO AUDIO",
            fill=_MUTED,
            font=f_eyebrow,
        )
        draw.text(
            (24, 32),
            "Mouth Frames In -> Characters Out (Animated Real Unseen Inference)",
            fill=_INK,
            font=f_title,
        )

        # 5 storyboard boxes across width 960
        phase = (step_i * 5) // max(1, n_steps)  # cycles 0..4 across loop
        y0, y1 = 74, 212

        # Box 1: Live Silent Input Frame
        b1_stroke = _ACCENT if phase == 0 else _INK
        draw.rectangle([(24, y0), (192, y1)], fill=_CARD, outline=b1_stroke, width=2 if phase == 0 else 1)
        draw.text((34, y0 + 8), "1. SILENT VIDEO", fill=_MUTED, font=f_mono)
        ov = Image.fromarray(np.asarray(overlay_frames[idx], dtype=np.uint8)).resize((148, 96), Image.Resampling.BILINEAR)
        canvas.paste(ov, (34, y0 + 28))

        # Arrow 1 -> 2
        draw.line([(192, 143), (214, 143)], fill=_ACCENT if phase == 0 else _MUTED, width=2)

        # Box 2: Mouth ROI 50x100
        b2_stroke = _ACCENT if phase == 1 else _INK
        draw.rectangle([(214, y0), (382, y1)], fill=_STAGE, outline=b2_stroke, width=2 if phase == 1 else 1)
        draw.text((224, y0 + 8), "2. MOUTH ROI", fill=(148, 163, 184), font=f_mono)
        roi = (
            Image.fromarray(np.asarray(mouth_frames[idx], dtype=np.uint8))
            .convert("L")
            .convert("RGB")
            .resize((148, 74), Image.Resampling.BILINEAR)
        )
        canvas.paste(roi, (224, y0 + 36))
        draw.text((224, y0 + 116), "50 x 100 x 1", fill=(203, 213, 225), font=f_mono)

        # Arrow 2 -> 3
        draw.line([(382, 143), (404, 143)], fill=_ACCENT if phase == 1 else _MUTED, width=2)

        # Box 3: 3D CNN
        b3_fill = (252, 240, 236) if phase == 2 else _CARD
        b3_stroke = _ACCENT if phase == 2 else _INK
        draw.rectangle([(404, y0), (558, y1)], fill=b3_fill, outline=b3_stroke, width=2 if phase == 2 else 1)
        draw.text((414, y0 + 10), "3. 3D CNN", fill=_MUTED, font=f_mono)
        draw.text((414, y0 + 40), "Spatiotemporal", fill=_INK, font=f_box)
        draw.text((414, y0 + 60), "Conv3d x3", fill=_INK, font=f_box)
        draw.text((414, y0 + 88), "32->64->96", fill=_ACCENT, font=f_mono)
        draw.text((414, y0 + 108), "T frames kept", fill=_MUTED, font=f_mono)

        # Arrow 3 -> 4
        draw.line([(558, 143), (580, 143)], fill=_ACCENT if phase == 2 else _MUTED, width=2)

        # Box 4: 2-Layer BiLSTM
        b4_fill = (252, 240, 236) if phase == 3 else _CARD
        b4_stroke = _ACCENT if phase == 3 else _INK
        draw.rectangle([(580, y0), (734, y1)], fill=b4_fill, outline=b4_stroke, width=2 if phase == 3 else 1)
        draw.text((590, y0 + 10), "4. 2x BILSTM", fill=_MUTED, font=f_mono)
        draw.text((590, y0 + 40), "Bidirectional", fill=_INK, font=f_box)
        draw.text((590, y0 + 60), "Sequence Head", fill=_INK, font=f_box)
        draw.text((590, y0 + 88), "256 x 2 hidden", fill=_ACCENT, font=f_mono)
        draw.text((590, y0 + 108), "3.41M params", fill=_MUTED, font=f_mono)

        # Arrow 4 -> 5
        draw.line([(734, 143), (756, 143)], fill=_ACCENT if phase >= 3 else _MUTED, width=2)

        # Box 5: Live Observed Output
        b5_fill = (252, 240, 236) if phase == 4 else _CARD
        draw.rectangle([(756, y0), (936, y1)], fill=b5_fill, outline=_ACCENT, width=2)
        draw.text((766, y0 + 10), f"5. CTC OUTPUT ({sample_id})", fill=_ACCENT, font=f_mono)
        live_prefix = _collapse_prefix(labels[: idx + 1])
        disp_txt = beam_text if step_i >= n_steps - 6 else (live_prefix or "...")
        draw.text((766, y0 + 42), "Pred:", fill=_MUTED, font=f_mono)
        draw.text((766, y0 + 58), disp_txt[:22], fill=_INK, font=f_box)
        draw.text((766, y0 + 88), "Ref:", fill=_SAGE, font=f_mono)
        draw.text((766, y0 + 104), ref_text[:22], fill=_MUTED, font=f_mono)

        # Footer progress & benchmark ticker
        draw.rectangle([(24, 228), (936, 260)], fill=_CARD, outline=_BORDER, width=1)
        frac = (idx + 1) / max(1, len(overlay_frames))
        draw.rectangle([(25, 254), (25 + int(910 * frac), 259)], fill=_ACCENT)
        draw.text(
            (36, 234),
            f"Unseen Speaker Benchmark: Val s15 Beam CER 56.14% · Test s1 Beam CER 56.18% · Frame {idx + 1:02d}/{len(overlay_frames)}",
            fill=_INK,
            font=f_mono,
        )
        frames_out.append(canvas)

    _save_gif(frames_out, out_path, duration_ms=duration_ms)


def generate_showcase_gifs(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    samples: Sequence[str] = DEFAULT_SAMPLES,
    beam_width: int = 10,
    stride: int = 2,
    duration_ms: int = 85,
    project_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    service = LipReadService(project_root=project_root or _PROJ_ROOT)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    try:
        for i, sample_id in enumerate(samples):
            res = service.predict_dataset_sample(
                sample_id=sample_id,
                checkpoint_path=checkpoint_path,
                beam_width=beam_width,
                include_visuals=True,
            )
            n_frames = len(res["overlay_frames"])
            indices = list(range(0, n_frames, max(1, stride)))
            if indices[-1] != n_frames - 1:
                indices.append(n_frames - 1)

            slug = sample_id.replace("/", "_")
            in_gif = out_root / f"{slug}_input.gif"
            out_gif = out_root / f"{slug}_output.gif"
            _render_input_gif(sample_id, res, in_gif, indices, duration_ms=duration_ms)
            _render_output_gif(sample_id, res, out_gif, indices, duration_ms=duration_ms)

            if i == 0:
                hero_gif = out_root / "hero_pipeline_animatic.gif"
                _render_hero_animatic(sample_id, res, hero_gif, indices, duration_ms=duration_ms)

            reval = res.get("reference_eval") or {}
            manifest.append(
                {
                    "sample_id": sample_id,
                    "input_gif": in_gif.name,
                    "output_gif": out_gif.name,
                    "reference": reval.get("reference", ""),
                    "greedy_text": res["greedy_text"],
                    "beam_text": res["beam_text"],
                    "beam_cer": reval.get("beam_cer"),
                    "beam_wer": reval.get("beam_wer"),
                    "detection_rate": res["extraction"]["detection_rate"],
                    "total_frames": n_frames,
                }
            )
    finally:
        service.close()

    (out_root / "artifacts_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate animated README sample input/output GIFs.")
    parser.add_argument("--checkpoint", type=str, default="runs/grid_v1/best.pt")
    parser.add_argument("--out-dir", type=str, default="docs/artifacts")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--samples", nargs="*", default=DEFAULT_SAMPLES)
    args = parser.parse_args()

    manifest = generate_showcase_gifs(
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        samples=args.samples,
        beam_width=args.beam_width,
        stride=args.stride,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
