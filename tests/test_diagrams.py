"""Tests for diagram-design generation and SVG export script."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def test_generate_readme_diagrams(tmp_path: Path) -> None:
    proj_root = Path(__file__).resolve().parents[1]
    run_dir = tmp_path / "run_demo"
    run_dir.mkdir(parents=True)
    out_dir = tmp_path / "diagrams"

    history = [
        {"epoch": 1, "train_loss": 3.2, "val_loss": 2.9, "val_cer": 0.65, "val_wer": 0.92},
        {"epoch": 2, "train_loss": 2.4, "val_loss": 2.1, "val_cer": 0.42, "val_wer": 0.74},
        {"epoch": 3, "train_loss": 1.6, "val_loss": 1.5, "val_cer": 0.25, "val_wer": 0.48},
    ]
    metrics = {
        "evaluated_speakers": ["s1"],
        "num_samples": 1000,
        "greedy": {"cer": 0.14, "wer": 0.26, "exact_match_rate": 0.55},
        "beam_search": {"cer": 0.11, "wer": 0.21, "exact_match_rate": 0.63},
    }
    (run_dir / "history.json").write_text(json.dumps(history), encoding="utf-8")
    (run_dir / "test_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(proj_root / "scripts" / "generate_readme_diagrams.py"),
            "--run-dir",
            str(run_dir),
            "--out-dir",
            str(out_dir),
        ],
        check=True,
    )
    assert (out_dir / "training_curves.html").exists()
    assert (out_dir / "training_curves.svg").exists()
    assert (out_dir / "unseen_evaluation.html").exists()
    assert (out_dir / "unseen_evaluation.svg").exists()

    # Also test Val + Test grouped comparison diagram branch
    val_metrics = {
        "evaluated_speakers": ["s15"],
        "num_samples": 1000,
        "greedy": {"cer": 0.16, "wer": 0.28, "exact_match_rate": 0.51},
        "beam_search": {"cer": 0.12, "wer": 0.22, "exact_match_rate": 0.60, "char_substitutions": 100, "char_deletions": 20, "char_insertions": 5},
    }
    (run_dir / "val_metrics.json").write_text(json.dumps(val_metrics), encoding="utf-8")
    out_dir_paired = tmp_path / "diagrams_paired"
    subprocess.run(
        [
            sys.executable,
            str(proj_root / "scripts" / "generate_readme_diagrams.py"),
            "--run-dir",
            str(run_dir),
            "--out-dir",
            str(out_dir_paired),
        ],
        check=True,
    )
    assert "Val s15 vs Test s1" in (out_dir_paired / "unseen_evaluation.html").read_text(encoding="utf-8")


def test_generate_readme_gifs_smoke(tmp_path: Path) -> None:
    proj_root = Path(__file__).resolve().parents[1]
    scripts_dir = str(proj_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from generate_readme_gifs import _render_hero_animatic, _render_input_gif, _render_output_gif
    import numpy as np

    overlay = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(6)]
    mouth = [np.full((50, 100, 3), 120, dtype=np.uint8) for _ in range(6)]
    res = {
        "overlay_frames": overlay,
        "mouth_rgb_frames": mouth,
        "frame_labels": ["b", "<blank>", "i", "n", "<blank>", " "],
        "frame_confidences": [0.9, 0.85, 0.92, 0.88, 0.8, 0.75],
        "beam_text": "bin",
        "greedy_text": "bin",
        "reference_eval": {"reference": "bin", "beam_cer": 0.0, "beam_wer": 0.0},
    }
    in_gif = tmp_path / "in.gif"
    out_gif = tmp_path / "out.gif"
    hero_gif = tmp_path / "hero.gif"
    _render_input_gif("s1/demo", res, in_gif, [0, 2, 4], duration_ms=80)
    _render_output_gif("s1/demo", res, out_gif, [0, 2, 4], duration_ms=80)
    _render_hero_animatic("s1/demo", res, hero_gif, [0, 2, 4], duration_ms=80)
    assert in_gif.exists() and in_gif.stat().st_size > 100
    assert out_gif.exists() and out_gif.stat().st_size > 100
    assert hero_gif.exists() and hero_gif.stat().st_size > 100
