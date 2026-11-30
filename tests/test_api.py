"""FastAPI backend integration tests."""

from __future__ import annotations

from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
import torch

from lipread.api import create_app
from lipread.config import ModelConfig, load_config
from lipread.model import LipReadNet
from lipread.service import LipReadService
from lipread.vocab import VOCAB_SIZE


def test_api_health_runs_and_predict(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    service = LipReadService(project_root=proj_dir)
    app = create_app(service=service)
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert "torch_version" in payload
    assert "source_dir" not in payload["dataset"]
    assert payload["dataset"]["source_configured"] is True

    runs_resp = client.get("/runs")
    assert runs_resp.status_code == 200
    assert runs_resp.json()["runs"] == []

    samples_resp = client.get("/dataset/samples")
    assert samples_resp.status_code == 200
    assert samples_resp.json()["samples"] == []

    # Save a small dummy checkpoint to test /predict end-to-end
    cfg = load_config(project_root=proj_dir)
    cfg.model = ModelConfig(
        in_channels=1, cnn_channels=[8, 16, 24], proj_dim=32, lstm_hidden_size=32
    )
    model = LipReadNet(cfg.model, vocab_size=VOCAB_SIZE)
    ckpt_path = proj_dir / "runs" / "test_run" / "best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"epoch": 1, "model_state_dict": model.state_dict(), "config": cfg.to_dict()},
        ckpt_path,
    )

    # Create a tiny synthetic AVI video (no audio)
    vid_path = tmp_path / "silent.avi"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (160, 120)
    )
    for _ in range(8):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    with vid_path.open("rb") as f:
        pred_resp = client.post(
            "/predict",
            files={"video": ("silent.avi", f, "video/x-msvideo")},
            data={"checkpoint_path": str(ckpt_path), "beam_width": "3"},
        )
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["extraction"]["total_frames"] == 8
    assert pred_data["extraction"]["audio_ignored"] is True
    assert pred_data["checkpoint"] == "test_run/best.pt"
    assert "greedy_text" in pred_data
    assert "beam_text" in pred_data

    # Reject checkpoint paths outside runs/
    outside_ckpt = tmp_path / "outside.pt"
    outside_ckpt.write_bytes(b"not-allowed")
    with vid_path.open("rb") as f:
        bad_resp = client.post(
            "/predict",
            files={"video": ("silent.avi", f, "video/x-msvideo")},
            data={"checkpoint_path": str(outside_ckpt), "beam_width": "3"},
        )
    assert bad_resp.status_code == 400
