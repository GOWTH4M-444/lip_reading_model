"""Integration smoke tests for CTC training loop and unseen-speaker evaluation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from lipread.config import load_config
from lipread.dataset import build_speaker_splits, save_speaker_splits
from lipread.evaluator import evaluate_checkpoint
from lipread.trainer import train_model


def test_end_to_end_training_and_unseen_evaluation(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    cfg = load_config(project_root=proj_dir)
    cfg.model.cnn_channels = [8, 16, 24]
    cfg.model.proj_dim = 32
    cfg.model.lstm_hidden_size = 32
    cfg.model.lstm_num_layers = 2
    cfg.train.batch_size = 2
    cfg.train.epochs = 2
    cfg.train.use_amp = False
    cfg.train.learning_rate = 1e-3

    # Build tiny synthetic dataset with 3 strictly disjoint speakers.
    rows = []
    processed_dir = proj_dir / "data" / "processed"
    for spk in ("s1", "s2", "s3"):
        for idx, phrase in enumerate(("bin blue", "set red")):
            utt = f"utt_{idx}"
            npy_path = processed_dir / spk / f"{utt}.npy"
            npy_path.parent.mkdir(parents=True, exist_ok=True)
            clip = np.random.randint(0, 255, size=(32, 50, 100, 1), dtype=np.uint8)
            np.save(npy_path, clip)
            rows.append(
                {
                    "sample_id": f"{spk}/{utt}",
                    "speaker_id": spk,
                    "utterance_id": utt,
                    "video_path": str(proj_dir / f"{spk}_{utt}.mpg"),
                    "align_path": str(proj_dir / f"{spk}_{utt}.align"),
                    "processed_path": str(npy_path),
                    "is_preprocessed": True,
                    "transcript": phrase,
                    "transcript_len": len(phrase),
                }
            )

    manifest_df = pd.DataFrame(rows)
    manifest_path = cfg.resolve_path(cfg.dataset.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(manifest_path, index=False)
    splits = save_speaker_splits(cfg, manifest_df)
    assert splits["disjoint_verified"] is True

    result = train_model(cfg, run_name="smoke_run", device_str="cpu")
    assert result.epochs_completed == 2
    assert Path(result.best_checkpoint).exists()
    assert Path(result.last_checkpoint).exists()

    eval_out = evaluate_checkpoint(
        checkpoint_path=result.best_checkpoint,
        config=cfg,
        split="test",
        beam_width=3,
        run_beam_search=True,
        device_str="cpu",
    )
    assert eval_out["unseen_speakers_verified"] is True
    assert eval_out["num_samples"] == 2
    assert "cer" in eval_out["greedy"]
    assert "wer" in eval_out["beam_search"]
    assert (Path(result.run_dir) / "test_metrics.json").exists()
    assert (Path(result.run_dir) / "test_predictions.csv").exists()
