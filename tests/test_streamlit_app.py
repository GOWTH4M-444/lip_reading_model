"""Tests for the redesigned Streamlit app sections and directory-privacy guarantees."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from lipread.config import load_config

_LEAKED_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/Users/|/home/|data set)", flags=re.IGNORECASE)


def _collect_visible_text(at: AppTest) -> list[str]:
    texts: list[str] = []
    for attr in ("markdown", "caption", "text", "subheader", "title", "code", "info", "success", "warning", "error"):
        for elem in getattr(at, attr, []):
            val = getattr(elem, "value", "")
            if val:
                texts.append(str(val))
    for elem in getattr(at, "metric", []):
        for field_name in ("label", "value", "delta"):
            val = getattr(elem, field_name, None)
            if val is not None:
                texts.append(str(val))
    for sb in getattr(at, "selectbox", []):
        texts.extend(str(opt) for opt in getattr(sb, "options", []))
    return texts


def test_streamlit_app_renders_all_sections_without_directory_leaks() -> None:
    proj_root = Path(__file__).resolve().parents[1]
    cfg = load_config(project_root=proj_root)
    app_path = proj_root / "app" / "streamlit_app.py"

    at = AppTest.from_file(str(app_path), default_timeout=25)
    at.run()
    assert not at.exception

    for theme_name in ("Light", "Dark"):
        at.sidebar.radio[1].set_value(theme_name).run()
        assert not at.exception, f"Exception switching theme to '{theme_name}'"

        for section in [
            "Live Lip Reading",
            "Evaluation & Splits",
            "Training Runs",
            "Architecture & API",
        ]:
            at.sidebar.radio[0].set_value(section).run()
            assert not at.exception, f"Exception in section '{section}' ({theme_name} theme)"

            rendered = "\n".join(_collect_visible_text(at))
            assert "LipRead Studio" in rendered
            assert "Print View: Ctrl+P" in rendered
            assert str(proj_root) not in rendered, f"Project root leaked in '{section}'"
            assert str(cfg.dataset.source_dir) not in rendered, f"Source dir leaked in '{section}'"
            assert not _LEAKED_PATH_RE.search(rendered), (
                f"Local host path leaked in '{section}' ({theme_name}): {rendered[:300]}"
            )


def test_ui_visualization_helpers_light_and_dark() -> None:
    proj_root = Path(__file__).resolve().parents[1]
    app_dir = str(proj_root / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from ui_helpers import (
        build_confidence_motion_figure,
        build_edit_breakdown_figure,
        build_error_distribution_figure,
        build_filmstrip,
        build_slot_accuracy_figure,
        build_val_vs_test_figure,
        build_word_diff_html,
        tint_svg_for_theme,
    )

    frames = [np.full((50, 100, 3), i * 10, dtype=np.uint8) for i in range(10)]
    labels = ["b", "<blank>", "i", "n", "<blank>", " ", "r", "e", "d", "<blank>"]
    confs = [0.9, 0.85, 0.88, 0.92, 0.8, 0.75, 0.82, 0.84, 0.86, 0.79]

    strip = build_filmstrip(frames, max_panels=5, panel_height=60, frame_labels=labels, frame_confidences=confs)
    assert strip is not None and strip.shape[0] == 60

    preds_df = pd.DataFrame(
        [
            {"sample_id": "s1/u1", "reference": "bin blue at f two now", "beam_prediction": "bin red at f two soon", "beam_cer": 0.25, "beam_wer": 0.33},
            {"sample_id": "s1/u2", "reference": "set green in a zero please", "beam_prediction": "set green in a zero please", "beam_cer": 0.0, "beam_wer": 0.0},
        ]
    )
    eval_res = {
        "evaluated_speakers": ["s1"],
        "greedy": {"cer": 0.2, "wer": 0.3},
        "beam_search": {
            "cer": 0.15,
            "wer": 0.25,
            "char_substitutions": 10,
            "char_deletions": 2,
            "char_insertions": 1,
            "word_substitutions": 4,
            "word_deletions": 1,
            "word_insertions": 0,
        },
    }

    for theme in ("Light", "Dark"):
        assert len(build_confidence_motion_figure(confs, labels, mouth_frames=frames, theme=theme).data) >= 2
        assert len(build_error_distribution_figure(preds_df, theme=theme).data) == 2
        assert len(build_edit_breakdown_figure(eval_res, theme=theme).data) == 3
        assert len(build_slot_accuracy_figure(preds_df, theme=theme).data) == 1
        assert len(build_val_vs_test_figure(eval_res, eval_res, theme=theme).data) == 2
        diff_html = build_word_diff_html("bin blue now", "bin now", theme=theme)
        assert "[missing: blue]" in diff_html

    tinted = tint_svg_for_theme('<svg><rect fill="#f5f5f5" stroke="#2d3142"/></svg>', theme="Dark")
    assert "#161b24" in tinted and "#f1f5f9" in tinted
