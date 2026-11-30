"""CLI to evaluate a trained checkpoint on unseen speakers (CER & WER)."""

from __future__ import annotations

import argparse
import json

from lipread.config import load_config
from lipread.evaluator import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LipReadNet on unseen speakers.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config override.")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val", "train"])
    parser.add_argument("--beam-width", type=int, default=10, help="CTC prefix beam search width.")
    parser.add_argument("--no-beam", action="store_true", help="Skip beam search (greedy only).")
    parser.add_argument("--device", type=str, default=None, help="Force cuda or cpu.")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to write metrics.")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else None
    result = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        config=cfg,
        split=args.split,
        beam_width=args.beam_width,
        run_beam_search=not args.no_beam,
        device_str=args.device,
        save_dir=args.save_dir,
    )
    summary = {
        "split": result["split"],
        "evaluated_speakers": result["evaluated_speakers"],
        "num_samples": result["num_samples"],
        "greedy_cer": result["greedy"]["cer"],
        "greedy_wer": result["greedy"]["wer"],
        "beam_cer": result["beam_search"]["cer"],
        "beam_wer": result["beam_search"]["wer"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
