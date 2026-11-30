"""Training loop for 3D CNN + 2-layer BiLSTM + CTC loss with unseen-speaker validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lipread.config import ProjectConfig
from lipread.dataset import LipReadDataset, collate_lipread_batch, load_split_dataframes
from lipread.decoder import ctc_greedy_decode
from lipread.metrics import compute_error_metrics
from lipread.model import LipReadNet
from lipread.vocab import BLANK_IDX, DEFAULT_VOCAB


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str | None = None) -> torch.device:
    if device_str:
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainRunResult:
    run_name: str
    run_dir: str
    best_checkpoint: str
    last_checkpoint: str
    best_val_cer: float
    best_val_wer: float
    epochs_completed: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def validate_epoch(
    model: LipReadNet,
    val_loader: DataLoader,
    criterion: nn.CTCLoss,
    device: torch.device,
    use_amp: bool = False,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate model on unseen validation speakers using Greedy CTC decoding."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    references: list[str] = []
    hypotheses: list[str] = []
    sample_preview: list[dict[str, str]] = []

    amp_enabled = use_amp and device.type == "cuda"
    with torch.no_grad():
        for b_idx, batch in enumerate(val_loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            videos = batch["videos"].to(device, non_blocking=True)
            video_lengths = batch["video_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                log_probs, out_lengths = model(videos, video_lengths)

            loss = criterion(
                log_probs.float().transpose(0, 1),
                targets,
                out_lengths.cpu(),
                target_lengths.cpu(),
            )
            if torch.isfinite(loss):
                total_loss += float(loss.item())
            num_batches += 1

            preds = ctc_greedy_decode(
                log_probs.float(), lengths=out_lengths, vocab=DEFAULT_VOCAB
            )
            refs = batch["transcripts"]
            references.extend(refs)
            hypotheses.extend(preds)

            if len(sample_preview) < 6:
                for sid, spk, ref, hyp in zip(
                    batch["sample_ids"], batch["speaker_ids"], refs, preds
                ):
                    if len(sample_preview) >= 6:
                        break
                    sample_preview.append(
                        {
                            "sample_id": sid,
                            "speaker_id": spk,
                            "reference": ref,
                            "prediction": hyp,
                        }
                    )

    err = compute_error_metrics(references, hypotheses)
    avg_loss = total_loss / max(1, num_batches)
    return {
        "val_loss": float(avg_loss),
        "val_cer": err.cer,
        "val_wer": err.wer,
        "val_exact_match": err.exact_match_rate,
        "val_samples": err.num_samples,
        "sample_preview": sample_preview,
    }


def train_model(
    config: ProjectConfig,
    run_name: str | None = None,
    device_str: str | None = None,
    resume_from: str | Path | None = None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    split_dfs: dict[str, Any] | None = None,
    on_epoch_end: Callable[[dict[str, Any]], None] | None = None,
) -> TrainRunResult:
    """Train LipReadNet with CTC loss and save checkpoints + live history."""
    seed_everything(config.train.seed)
    device = resolve_device(device_str)
    amp_enabled = config.train.use_amp and device.type == "cuda"

    if split_dfs is None:
        split_dfs = load_split_dataframes(config, require_preprocessed=True)

    train_df = split_dfs["train"]
    val_df = split_dfs["val"]
    if len(train_df) == 0:
        raise ValueError("Training split has 0 preprocessed samples.")
    if len(val_df) == 0:
        raise ValueError("Validation split has 0 preprocessed samples.")

    # Enforce strict speaker-disjointness at train start.
    train_spks = set(train_df["speaker_id"].astype(str).unique())
    val_spks = set(val_df["speaker_id"].astype(str).unique())
    if train_spks & val_spks:
        raise ValueError(f"Speaker leakage detected between train and val: {train_spks & val_spks}")

    train_ds = LipReadDataset(
        records=train_df,
        expected_channels=config.model.in_channels,
        vocab=DEFAULT_VOCAB,
        is_train=True,
        horizontal_flip_prob=config.train.horizontal_flip_prob,
        temporal_mask_prob=config.train.temporal_mask_prob,
        max_temporal_mask_frames=config.train.max_temporal_mask_frames,
        brightness_jitter=config.train.brightness_jitter,
    )
    val_ds = LipReadDataset(
        records=val_df,
        expected_channels=config.model.in_channels,
        vocab=DEFAULT_VOCAB,
        is_train=False,
    )

    # Windows PyTorch pin_memory_thread can hang/crash during process teardown.
    pin_memory = (device.type == "cuda") and (os.name != "nt")
    train_loader = DataLoader(
        train_ds,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.num_workers,
        collate_fn=collate_lipread_batch,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        collate_fn=collate_lipread_batch,
        pin_memory=pin_memory,
    )

    run_id = run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    runs_root = config.resolve_path(config.train.runs_dir)
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_file = run_dir / "STOP"
    if stop_file.exists():
        stop_file.unlink()

    model = LipReadNet(config.model, vocab_size=DEFAULT_VOCAB.size).to(device)
    criterion = nn.CTCLoss(blank=BLANK_IDX, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )
    total_epochs = max(1, config.train.epochs)
    steps_per_epoch = (
        min(len(train_loader), max_train_batches)
        if max_train_batches is not None
        else len(train_loader)
    )
    total_steps = max(1, total_epochs * max(1, steps_per_epoch))
    scheduler_type = getattr(config.train, "scheduler_type", "cosine").lower()
    if scheduler_type == "onecycle":
        scheduler: Any = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.train.learning_rate,
            total_steps=total_steps,
            pct_start=0.15,
            anneal_strategy="cos",
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs, eta_min=max(1e-6, config.train.learning_rate * 0.05)
        )
    scheduler_steps_taken = 0
    scaler = torch.amp.GradScaler(device="cuda", enabled=amp_enabled)

    start_epoch = 1
    best_val_cer = float("inf")
    best_val_wer = float("inf")
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []

    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_cer = float(ckpt.get("best_val_cer", float("inf")))
        best_val_wer = float(ckpt.get("best_val_wer", float("inf")))
        history_file = run_dir / "history.json"
        if history_file.exists():
            history = json.loads(history_file.read_text(encoding="utf-8"))

    _write_json(
        run_dir / "run_config.json",
        {
            "run_name": run_id,
            "config": config.to_dict(),
            "model_summary": model.architecture_summary(),
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "train_speakers": sorted(train_spks),
            "val_speakers": sorted(val_spks),
            "device": str(device),
            "amp_enabled": amp_enabled,
        },
    )

    best_ckpt_path = run_dir / "best.pt"
    last_ckpt_path = run_dir / "last.pt"
    run_start_time = time.time()
    patience_counter = 0
    final_status = "completed"

    for epoch in range(start_epoch, total_epochs + 1):
        if stop_file.exists():
            final_status = "stopped"
            break

        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        train_batches = 0
        optimizer_stepped = False

        _write_json(
            run_dir / "status.json",
            {
                "status": "running",
                "current_epoch": epoch,
                "total_epochs": total_epochs,
                "device": str(device),
                "best_val_cer": None if math.isinf(best_val_cer) else best_val_cer,
                "best_val_wer": None if math.isinf(best_val_wer) else best_val_wer,
                "elapsed_sec": round(time.time() - run_start_time, 2),
            },
        )

        for b_idx, batch in enumerate(train_loader):
            if max_train_batches is not None and b_idx >= max_train_batches:
                break
            if stop_file.exists():
                final_status = "stopped"
                break

            videos = batch["videos"].to(device, non_blocking=True)
            video_lengths = batch["video_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                log_probs, out_lengths = model(videos, video_lengths)

            loss = criterion(
                log_probs.float().transpose(0, 1),
                targets,
                out_lengths.cpu(),
                target_lengths.cpu(),
            )
            if not torch.isfinite(loss):
                continue

            prev_scale = scaler.get_scale() if amp_enabled else 1.0
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            if (not amp_enabled) or (scaler.get_scale() >= prev_scale):
                optimizer_stepped = True
                if scheduler_type == "onecycle" and scheduler_steps_taken < total_steps:
                    scheduler.step()
                    scheduler_steps_taken += 1

            running_loss += float(loss.item())
            train_batches += 1

        if final_status == "stopped":
            break

        if scheduler_type != "onecycle" and optimizer_stepped:
            scheduler.step()
        train_loss = running_loss / max(1, train_batches)
        val_stats = validate_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=amp_enabled,
            max_batches=max_val_batches,
        )
        epoch_sec = time.time() - epoch_start
        current_lr = float(optimizer.param_groups[0]["lr"])

        is_best = (
            val_stats["val_cer"] < best_val_cer
            or (
                math.isclose(val_stats["val_cer"], best_val_cer)
                and val_stats["val_wer"] < best_val_wer
            )
            or (
                math.isclose(val_stats["val_cer"], best_val_cer)
                and math.isclose(val_stats["val_wer"], best_val_wer)
                and val_stats["val_loss"] < best_val_loss
            )
        )
        if is_best:
            best_val_cer = val_stats["val_cer"]
            best_val_wer = val_stats["val_wer"]
            best_val_loss = val_stats["val_loss"]
            patience_counter = 0
        else:
            patience_counter += 1

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_cer": float(best_val_cer),
            "best_val_wer": float(best_val_wer),
            "val_stats": {
                k: v for k, v in val_stats.items() if k != "sample_preview"
            },
            "config": config.to_dict(),
        }
        torch.save(ckpt_payload, last_ckpt_path)
        if is_best or not best_ckpt_path.exists():
            torch.save(ckpt_payload, best_ckpt_path)

        epoch_record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_stats["val_loss"]),
            "val_cer": float(val_stats["val_cer"]),
            "val_wer": float(val_stats["val_wer"]),
            "val_exact_match": float(val_stats["val_exact_match"]),
            "lr": current_lr,
            "epoch_sec": round(epoch_sec, 2),
            "is_best": is_best,
            "sample_preview": val_stats["sample_preview"],
        }
        history.append(epoch_record)
        _write_json(run_dir / "history.json", history)

        if on_epoch_end:
            on_epoch_end(epoch_record)

        if (
            config.train.early_stopping_patience > 0
            and patience_counter >= config.train.early_stopping_patience
        ):
            final_status = "early_stopped"
            break

    _write_json(
        run_dir / "status.json",
        {
            "status": final_status,
            "current_epoch": len(history),
            "total_epochs": total_epochs,
            "device": str(device),
            "best_val_cer": None if math.isinf(best_val_cer) else best_val_cer,
            "best_val_wer": None if math.isinf(best_val_wer) else best_val_wer,
            "elapsed_sec": round(time.time() - run_start_time, 2),
        },
    )

    return TrainRunResult(
        run_name=run_id,
        run_dir=str(run_dir),
        best_checkpoint=str(best_ckpt_path),
        last_checkpoint=str(last_ckpt_path),
        best_val_cer=0.0 if math.isinf(best_val_cer) else float(best_val_cer),
        best_val_wer=0.0 if math.isinf(best_val_wer) else float(best_val_wer),
        epochs_completed=len(history),
        status=final_status,
    )
