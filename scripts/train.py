"""CLI to train the 3D CNN + 2-layer BiLSTM + CTC lip-reading model."""

from __future__ import annotations

import argparse
import json

from lipread.config import load_config
from lipread.trainer import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LipReadNet with CTC loss.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--run-name", type=str, default=None, help="Run directory name under runs/.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--scheduler", type=str, default=None, choices=["onecycle", "cosine"], help="LR scheduler type.")
    parser.add_argument("--device", type=str, default=None, help="Force cuda or cpu.")
    parser.add_argument("--resume-from", type=str, default=None, help="Checkpoint path to resume from.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")
    parser.add_argument("--max-train-batches", type=int, default=None, help="Cap batches per train epoch.")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Cap batches per val epoch.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.learning_rate = args.lr
    if args.scheduler is not None:
        cfg.train.scheduler_type = args.scheduler
    if args.no_amp:
        cfg.train.use_amp = False

    def _log_epoch(rec: dict) -> None:
        print(
            f"[Epoch {rec['epoch']:03d}] "
            f"train_loss={rec['train_loss']:.4f} | "
            f"val_loss={rec['val_loss']:.4f} | "
            f"val_CER={rec['val_cer']*100:.2f}% | "
            f"val_WER={rec['val_wer']*100:.2f}% | "
            f"time={rec['epoch_sec']:.1f}s"
            + (" *BEST*" if rec["is_best"] else "")
        )

    result = train_model(
        config=cfg,
        run_name=args.run_name,
        device_str=args.device,
        resume_from=args.resume_from,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        on_epoch_end=_log_epoch,
    )
    print("\nTraining finished:", json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
