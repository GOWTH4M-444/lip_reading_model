"""Tests for MediaPipe mouth ROI extraction on real GRID frames and fallback behavior."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from lipread.config import PreprocessConfig, get_project_root, load_config
from lipread.mouth_extractor import MouthExtractor


def test_mouth_extractor_fallback_on_blank_frames() -> None:
    cfg = PreprocessConfig(mouth_height=50, mouth_width=100, channels=1, allow_center_fallback=True)
    frames = [np.zeros((288, 360, 3), dtype=np.uint8) for _ in range(5)]
    with MouthExtractor(cfg, project_root=get_project_root()) as extractor:
        res = extractor.extract_from_frames(frames, render_overlays=True)

    assert res.mouth_frames.shape == (5, 50, 100, 1)
    assert res.mouth_frames.dtype == np.uint8
    assert res.metadata.used_fallback is True
    assert res.metadata.audio_ignored is True
    assert res.overlay_frames is not None and len(res.overlay_frames) == 5


def test_mouth_extractor_on_real_grid_sample() -> None:
    root = get_project_root()
    proj_cfg = load_config(project_root=root)
    s1_zip = Path(proj_cfg.dataset.source_dir) / "s1.zip"
    raw_s1 = root / "data" / "raw" / "videos" / "s1"

    tmp_path: Path | None = None
    sample_video: Path | None = None
    if s1_zip.exists():
        with zipfile.ZipFile(s1_zip, "r") as zf:
            mpg_name = next(
                n for n in zf.namelist() if n.endswith(".mpg") and not n.startswith("__MACOSX")
            )
            with tempfile.NamedTemporaryFile(suffix=".mpg", delete=False) as tmp:
                tmp.write(zf.read(mpg_name))
                tmp_path = Path(tmp.name)
                sample_video = tmp_path
    elif raw_s1.exists():
        sample_video = next(raw_s1.glob("*.mpg"), None)

    if sample_video is None:
        return

    try:
        cfg = PreprocessConfig(mouth_height=50, mouth_width=100, channels=1)
        with MouthExtractor(cfg, project_root=root) as extractor:
            res = extractor.extract_from_video(sample_video, render_overlays=True)

        assert res.mouth_frames.shape == (75, 50, 100, 1)
        assert res.metadata.detected_frames >= 70
        assert res.metadata.used_fallback is False
        assert res.metadata.audio_ignored is True
        assert res.overlay_frames is not None and len(res.overlay_frames) == 75
        assert res.mouth_rgb_frames is not None and len(res.mouth_rgb_frames) == 75
    finally:
        if tmp_path is not None and tmp_path.exists():
            os.remove(tmp_path)
