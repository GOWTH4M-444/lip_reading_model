"""CLI to inspect GRID archives, extract videos/alignments, build splits, and extract mouth ROIs."""

from __future__ import annotations

import argparse
import json

from tqdm import tqdm

from lipread.config import load_config
from lipread.dataset import (
    extract_grid_dataset,
    preprocess_dataset,
    save_speaker_splits,
    scan_dataset_status,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare GRID silent lip-reading dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--extract", action="store_true", help="Extract zip archives to data/raw.")
    parser.add_argument("--build-splits", action="store_true", help="Build speaker-disjoint splits.")
    parser.add_argument("--preprocess", action="store_true", help="Extract mouth ROI .npy clips.")
    parser.add_argument("--speakers", nargs="*", default=None, help="Optional speaker filter (e.g. s1 s10).")
    parser.add_argument("--limit", type=int, default=None, help="Optional max utterances to preprocess.")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker processes for mouth ROI extraction.")
    parser.add_argument("--landmark-stride", type=int, default=5, help="Run lip detector every N frames and interpolate smoothly in between.")
    parser.add_argument("--force", action="store_true", help="Re-extract or re-preprocess existing files.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    status = scan_dataset_status(cfg)
    print("Source Status:", json.dumps(status.to_dict(), indent=2))

    manifest_df = None
    if args.extract:
        print("\nExtracting GRID archives...")
        summary, manifest_df = extract_grid_dataset(cfg, speakers=args.speakers, force=args.force)
        print("Extraction Summary:", json.dumps(summary, indent=2))

    if args.build_splits:
        print("\nBuilding speaker-disjoint splits...")
        splits = save_speaker_splits(cfg, manifest_df=manifest_df)
        print("Splits:", json.dumps(splits, indent=2))

    if args.preprocess:
        cfg.preprocess.landmark_stride = max(1, int(args.landmark_stride))
        print(f"\nExtracting mouth ROIs (no audio, workers={args.workers}, landmark_stride={cfg.preprocess.landmark_stride})...")
        pbar = tqdm(total=0, desc="Preprocessing", unit="clip")

        def _progress(done: int, total: int, sample_id: str) -> None:
            if pbar.total != total:
                pbar.total = total
                pbar.refresh()
            pbar.n = done
            pbar.set_postfix_str(sample_id)
            pbar.refresh()

        result = preprocess_dataset(
            cfg,
            extractor=None,
            speakers=args.speakers,
            limit=args.limit,
            force=args.force,
            workers=args.workers,
            on_progress=_progress,
        )
        pbar.close()
        print("Preprocess Summary:", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
