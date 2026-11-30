"""Checkpoint loading and unseen-speaker CER/WER evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

from lipread.config import ProjectConfig, config_from_dict, load_config
from lipread.dataset import LipReadDataset, collate_lipread_batch, load_split_dataframes
from lipread.decoder import ctc_greedy_decode, ctc_prefix_beam_search
from lipread.metrics import (
    compute_error_metrics,
    compute_speaker_breakdown,
    sample_cer,
    sample_wer,
)
from lipread.model import LipReadNet
from lipread.trainer import resolve_device
from lipread.vocab import DEFAULT_VOCAB


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device_str: str | None = None,
    project_root: str | Path | None = None,
) -> tuple[LipReadNet, ProjectConfig, torch.device, dict[str, Any]]:
    """Restore LipReadNet and its ProjectConfig from a saved checkpoint."""
    device = resolve_device(device_str)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config")
    cfg = (
        config_from_dict(cfg_dict, project_root=project_root)
        if cfg_dict
        else load_config(project_root=project_root)
    )
    model = LipReadNet(cfg.model, vocab_size=DEFAULT_VOCAB.size).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg, device, ckpt


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    config: ProjectConfig | None = None,
    split: str = "test",
    beam_width: int = 10,
    run_beam_search: bool = True,
    max_batches: int | None = None,
    device_str: str | None = None,
    save_dir: str | Path | None = None,
    split_dfs: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint strictly on held-out unseen speakers."""
    ckpt_path = Path(checkpoint_path)
    model, ckpt_cfg, device, ckpt_meta = load_model_from_checkpoint(
        ckpt_path, device_str=device_str, project_root=config.project_root if config else None
    )
    active_cfg = config or ckpt_cfg

    if split_dfs is None:
        split_dfs = load_split_dataframes(active_cfg, require_preprocessed=True)
    if split not in split_dfs:
        raise ValueError(f"Unknown split '{split}'. Expected one of {list(split_dfs.keys())}")

    eval_df = split_dfs[split]
    if eval_df.empty:
        raise ValueError(f"Split '{split}' has 0 preprocessed samples.")

    # Verify unseen-speaker isolation relative to train split if present.
    train_spks = set(split_dfs["train"]["speaker_id"].astype(str).unique()) if not split_dfs["train"].empty else set()
    eval_spks = set(eval_df["speaker_id"].astype(str).unique())
    if split != "train" and (train_spks & eval_spks):
        raise ValueError(
            f"Unseen speaker verification failed: {train_spks & eval_spks} appear in both train and {split}"
        )

    ds = LipReadDataset(
        records=eval_df,
        expected_channels=active_cfg.model.in_channels,
        vocab=DEFAULT_VOCAB,
        is_train=False,
    )
    loader = DataLoader(
        ds,
        batch_size=active_cfg.train.batch_size,
        shuffle=False,
        num_workers=active_cfg.train.num_workers,
        collate_fn=collate_lipread_batch,
    )

    rows: list[dict[str, Any]] = []
    refs: list[str] = []
    greedy_hyps: list[str] = []
    beam_hyps: list[str] = []

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            videos = batch["videos"].to(device)
            video_lengths = batch["video_lengths"].to(device)
            log_probs, out_lengths = model(videos, video_lengths)

            greedy_preds = ctc_greedy_decode(
                log_probs, lengths=out_lengths, vocab=DEFAULT_VOCAB
            )
            beam_preds = (
                ctc_prefix_beam_search(
                    log_probs,
                    beam_width=beam_width,
                    lengths=out_lengths,
                    vocab=DEFAULT_VOCAB,
                )
                if run_beam_search
                else greedy_preds
            )

            for sid, spk, ref, g_pred, b_pred in zip(
                batch["sample_ids"],
                batch["speaker_ids"],
                batch["transcripts"],
                greedy_preds,
                beam_preds,
            ):
                refs.append(ref)
                greedy_hyps.append(g_pred)
                beam_hyps.append(b_pred)
                g_cer = sample_cer(ref, g_pred).error_rate
                g_wer = sample_wer(ref, g_pred).error_rate
                b_cer = sample_cer(ref, b_pred).error_rate
                b_wer = sample_wer(ref, b_pred).error_rate
                rows.append(
                    {
                        "sample_id": sid,
                        "speaker_id": spk,
                        "reference": ref,
                        "greedy_prediction": g_pred,
                        "beam_prediction": b_pred,
                        "greedy_cer": round(g_cer, 4),
                        "greedy_wer": round(g_wer, 4),
                        "beam_cer": round(b_cer, 4),
                        "beam_wer": round(b_wer, 4),
                    }
                )

    greedy_summary = compute_error_metrics(refs, greedy_hyps).to_dict()
    beam_summary = (
        compute_error_metrics(refs, beam_hyps).to_dict()
        if run_beam_search
        else greedy_summary
    )
    per_speaker_greedy = compute_speaker_breakdown(
        rows, ref_key="reference", hyp_key="greedy_prediction"
    )
    per_speaker_beam = (
        compute_speaker_breakdown(
            rows, ref_key="reference", hyp_key="beam_prediction"
        )
        if run_beam_search
        else per_speaker_greedy
    )

    result = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": int(ckpt_meta.get("epoch", 0)),
        "split": split,
        "unseen_speakers_verified": split != "train",
        "evaluated_speakers": sorted(eval_spks),
        "num_samples": len(rows),
        "beam_width": beam_width if run_beam_search else 1,
        "greedy": greedy_summary,
        "beam_search": beam_summary,
        "per_speaker_greedy": per_speaker_greedy,
        "per_speaker_beam": per_speaker_beam,
        "sample_predictions": rows[:50],
    }

    target_dir = Path(save_dir) if save_dir is not None else ckpt_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / f"{split}_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(target_dir / f"{split}_predictions.csv", index=False)
    return result
