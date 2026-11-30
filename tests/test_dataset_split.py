"""Tests for speaker-disjoint dataset splitting, archive discovery, and PyTorch Dataset."""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch

from lipread.config import load_config
from lipread.dataset import (
    LipReadDataset,
    build_speaker_splits,
    collate_lipread_batch,
    extract_grid_dataset,
    load_split_dataframes,
    save_speaker_splits,
    scan_dataset_status,
)


def test_speaker_disjoint_splits_small_and_full() -> None:
    # 34 GRID speakers (s1..s34 excluding s21)
    speakers = [f"s{i}" for i in range(1, 35) if i != 21]
    splits = build_speaker_splits(speakers)
    train_s = set(splits["train_speakers"])
    val_s = set(splits["val_speakers"])
    test_s = set(splits["test_speakers"])

    assert len(train_s) + len(val_s) + len(test_s) == len(speakers)
    assert not (train_s & val_s)
    assert not (train_s & test_s)
    assert not (val_s & test_s)
    assert {"s1", "s2", "s20", "s22"}.issubset(test_s)
    assert {"s3", "s4"}.issubset(val_s)

    # Small 3-speaker case
    small = build_speaker_splits(["s1", "s10", "s11"])
    assert len(small["train_speakers"]) == 1
    assert len(small["val_speakers"]) == 1
    assert len(small["test_speakers"]) == 1

    with pytest.raises(ValueError):
        build_speaker_splits(["s1", "s10"])


def test_archive_extraction_manifest_and_dataloader(tmp_path: Path) -> None:
    # Create synthetic GRID-style zips inside tmp_path/source
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()

    # Build alignments.zip with 3 speakers, 2 utterances each + __MACOSX noise
    with zipfile.ZipFile(source_dir / "alignments.zip", "w") as zf:
        zf.writestr("__MACOSX/alignments/._junk", b"junk")
        for spk in ("s1", "s2", "s3"):
            for utt in ("bbaf2n", "swab3s"):
                content = "0 1000 sil\n1000 3000 bin\n3000 5000 blue\n5000 8000 sil\n"
                zf.writestr(f"alignments/{spk}/{utt}.align", content)

    for spk in ("s1", "s2", "s3"):
        with zipfile.ZipFile(source_dir / f"{spk}.zip", "w") as zf:
            zf.writestr(f"__MACOSX/{spk}/._bbaf2n.mpg", b"junk")
            for utt in ("bbaf2n", "swab3s"):
                zf.writestr(f"{spk}/{utt}.mpg", b"fake-video-bytes")

    cfg = load_config(project_root=proj_dir)
    cfg.dataset.source_dir = str(source_dir)

    status = scan_dataset_status(cfg)
    assert status.alignments_archive_ready is True
    assert status.valid_speaker_zips == ["s1", "s2", "s3"]

    summary, manifest_df = extract_grid_dataset(cfg)
    assert summary["manifest_rows"] == 6
    assert len(manifest_df) == 6

    # Populate cached .npy mouth sequences directly for dataloader test
    for row in manifest_df.itertuples(index=False):
        npy_path = Path(row.processed_path)
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        # Variable T lengths (35 vs 40) to test padding
        t_len = 35 if row.utterance_id == "bbaf2n" else 40
        clip = np.random.randint(0, 255, size=(t_len, 50, 100, 1), dtype=np.uint8)
        np.save(npy_path, clip)

    from lipread.dataset import build_manifest

    manifest_df = build_manifest(cfg)
    assert manifest_df["is_preprocessed"].all()

    splits = save_speaker_splits(cfg, manifest_df)
    assert splits["disjoint_verified"] is True

    split_dfs = load_split_dataframes(cfg, require_preprocessed=True)
    assert len(split_dfs["train"]) == 2
    assert len(split_dfs["val"]) == 2
    assert len(split_dfs["test"]) == 2

    train_ds = LipReadDataset(split_dfs["train"], expected_channels=1, is_train=True)
    batch = collate_lipread_batch([train_ds[0], train_ds[1]])
    assert batch["videos"].shape == (2, 1, 40, 50, 100)
    assert torch.equal(batch["video_lengths"], torch.tensor([35, 40]))
    assert batch["transcripts"] == ["bin blue", "bin blue"]


def test_shifted_alignment_speaker_matching(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    raw_vid = proj / "data" / "raw" / "videos" / "s10"
    raw_aln = proj / "data" / "raw" / "alignments" / "s13"
    raw_vid.mkdir(parents=True)
    raw_aln.mkdir(parents=True)
    (raw_vid / "bbab8n.mpg").write_bytes(b"fake")
    (raw_aln / "bbab8n.align").write_text("0 1000 sil\n1000 3000 bin\n3000 5000 blue\n")

    cfg = load_config(project_root=proj)
    from lipread.dataset import build_manifest

    df = build_manifest(cfg)
    assert len(df) == 1
    assert df.iloc[0]["speaker_id"] == "s10"
    assert df.iloc[0]["align_speaker_id"] == "s13"
    assert df.iloc[0]["transcript"] == "bin blue"
