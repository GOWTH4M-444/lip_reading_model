"""GRID dataset discovery, extraction, speaker-disjoint splitting, and PyTorch Dataset."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
import re
import shutil
from typing import Any, Callable, Sequence
import zipfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from lipread.config import ProjectConfig
from lipread.vocab import DEFAULT_VOCAB, Vocab, parse_align_file

_SPEAKER_RE = re.compile(r"^s(\d+)$", re.IGNORECASE)
_VIDEO_EXTS = {".mpg", ".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass
class SourceStatus:
    source_dir: str
    source_dir_exists: bool
    alignments_archive_ready: bool
    alignments_extracted: bool
    valid_speaker_zips: list[str]
    invalid_speaker_zips: list[str]
    extracted_speakers: list[str]
    processed_speakers: list[str]
    manifest_utterances: int
    processed_utterances: int
    active_crdownloads: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _speaker_sort_key(speaker_id: str) -> tuple[int, str]:
    match = _SPEAKER_RE.match(speaker_id)
    if match:
        return (int(match.group(1)), speaker_id)
    return (10**9, speaker_id)


def _is_zip_valid(zip_path: Path) -> bool:
    if not zip_path.exists() or not zip_path.is_file():
        return False
    try:
        if not zipfile.is_zipfile(zip_path):
            return False
        with zipfile.ZipFile(zip_path, "r") as zf:
            _ = zf.namelist()
        return True
    except (zipfile.BadZipFile, OSError, EOFError):
        return False


def _is_ignored_zip_member(member_name: str) -> bool:
    parts = Path(member_name).parts
    if any(part == "__MACOSX" or part.startswith("._") or part == ".DS_Store" for part in parts):
        return True
    return member_name.endswith("/")


def scan_dataset_status(config: ProjectConfig) -> SourceStatus:
    """Inspect source_dir, raw_dir, and processed_dir without modifying source files."""
    source_dir = Path(config.dataset.source_dir)
    raw_dir = config.resolve_path(config.dataset.raw_dir)
    processed_dir = config.resolve_path(config.dataset.processed_dir)
    manifest_path = config.resolve_path(config.dataset.manifest_path)

    valid_zips: list[str] = []
    invalid_zips: list[str] = []
    alignments_ready = False

    if source_dir.exists():
        align_zip = source_dir / "alignments.zip"
        align_dir = source_dir / "alignments"
        alignments_ready = _is_zip_valid(align_zip) or align_dir.is_dir()

        for entry in source_dir.iterdir():
            if entry.is_file() and entry.suffix.lower() == ".zip":
                stem = entry.stem.lower()
                if _SPEAKER_RE.match(stem):
                    if _is_zip_valid(entry):
                        valid_zips.append(stem)
                    else:
                        invalid_zips.append(stem)
            elif entry.is_dir() and _SPEAKER_RE.match(entry.name.lower()):
                valid_zips.append(entry.name.lower())

    valid_zips = sorted(set(valid_zips), key=_speaker_sort_key)
    invalid_zips = sorted(set(invalid_zips), key=_speaker_sort_key)

    raw_align_dir = raw_dir / "alignments"
    raw_videos_dir = raw_dir / "videos"
    alignments_extracted = raw_align_dir.exists() and any(raw_align_dir.rglob("*.align"))

    extracted_speakers: list[str] = []
    if raw_videos_dir.exists():
        for spk_dir in raw_videos_dir.iterdir():
            if spk_dir.is_dir() and any(
                p.suffix.lower() in _VIDEO_EXTS for p in spk_dir.iterdir()
            ):
                extracted_speakers.append(spk_dir.name.lower())
    extracted_speakers = sorted(set(extracted_speakers), key=_speaker_sort_key)

    processed_speakers: list[str] = []
    processed_utterances = 0
    if processed_dir.exists():
        for spk_dir in processed_dir.iterdir():
            if spk_dir.is_dir():
                npys = list(spk_dir.glob("*.npy"))
                if npys:
                    processed_speakers.append(spk_dir.name.lower())
                    processed_utterances += len(npys)
    processed_speakers = sorted(set(processed_speakers), key=_speaker_sort_key)

    manifest_utterances = 0
    if manifest_path.exists():
        try:
            manifest_utterances = len(pd.read_csv(manifest_path))
        except Exception:
            manifest_utterances = 0

    downloads_parent = source_dir.parent if source_dir.parent.exists() else source_dir
    crdownloads = 0
    if downloads_parent.exists():
        crdownloads = len(list(downloads_parent.glob("*.crdownload")))
    if source_dir.exists() and source_dir != downloads_parent:
        crdownloads += len(list(source_dir.glob("*.crdownload")))

    return SourceStatus(
        source_dir=str(source_dir),
        source_dir_exists=source_dir.exists(),
        alignments_archive_ready=alignments_ready,
        alignments_extracted=alignments_extracted,
        valid_speaker_zips=valid_zips,
        invalid_speaker_zips=invalid_zips,
        extracted_speakers=extracted_speakers,
        processed_speakers=processed_speakers,
        manifest_utterances=manifest_utterances,
        processed_utterances=processed_utterances,
        active_crdownloads=crdownloads,
    )


def _extract_alignments(source_dir: Path, raw_align_dir: Path, force: bool = False) -> int:
    align_zip = source_dir / "alignments.zip"
    align_folder = source_dir / "alignments"
    raw_align_dir.mkdir(parents=True, exist_ok=True)

    if not force and any(raw_align_dir.rglob("*.align")):
        return sum(1 for _ in raw_align_dir.rglob("*.align"))

    extracted = 0
    if _is_zip_valid(align_zip):
        with zipfile.ZipFile(align_zip, "r") as zf:
            for member in zf.namelist():
                if _is_ignored_zip_member(member):
                    continue
                member_path = Path(member)
                if member_path.suffix.lower() != ".align":
                    continue
                # Find speaker directory in member path (e.g. alignments/s1/bbaf2n.align)
                speaker_id = next(
                    (part.lower() for part in member_path.parts if _SPEAKER_RE.match(part)),
                    None,
                )
                if speaker_id is None:
                    continue
                target_dir = raw_align_dir / speaker_id
                target_dir.mkdir(parents=True, exist_ok=True)
                target_file = target_dir / member_path.name
                with zf.open(member) as src, target_file.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted += 1
    elif align_folder.is_dir():
        for align_file in align_folder.rglob("*.align"):
            if align_file.name.startswith("._"):
                continue
            speaker_id = next(
                (part.lower() for part in align_file.parts if _SPEAKER_RE.match(part)),
                align_file.parent.name.lower(),
            )
            target_dir = raw_align_dir / speaker_id
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(align_file, target_dir / align_file.name)
            extracted += 1

    return extracted


def _extract_speaker_videos(
    source_dir: Path,
    raw_videos_dir: Path,
    speakers: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, int]:
    raw_videos_dir.mkdir(parents=True, exist_ok=True)
    target_filter = {s.lower() for s in speakers} if speakers else None
    counts: dict[str, int] = {}

    candidates: list[tuple[str, Path]] = []
    if source_dir.exists():
        for entry in source_dir.iterdir():
            stem = entry.stem.lower() if entry.is_file() else entry.name.lower()
            if not _SPEAKER_RE.match(stem):
                continue
            if target_filter is not None and stem not in target_filter:
                continue
            if entry.is_file() and entry.suffix.lower() == ".zip" and _is_zip_valid(entry):
                candidates.append((stem, entry))
            elif entry.is_dir():
                candidates.append((stem, entry))

    candidates.sort(key=lambda item: _speaker_sort_key(item[0]))
    for speaker_id, src_path in candidates:
        spk_out_dir = raw_videos_dir / speaker_id
        existing = (
            list(spk_out_dir.glob("*")) if spk_out_dir.exists() else []
        )
        existing_videos = [p for p in existing if p.suffix.lower() in _VIDEO_EXTS]
        if existing_videos and not force:
            counts[speaker_id] = len(existing_videos)
            continue

        spk_out_dir.mkdir(parents=True, exist_ok=True)
        extracted = 0
        if src_path.is_file():
            with zipfile.ZipFile(src_path, "r") as zf:
                for member in zf.namelist():
                    if _is_ignored_zip_member(member):
                        continue
                    member_path = Path(member)
                    if member_path.suffix.lower() not in _VIDEO_EXTS:
                        continue
                    target_file = spk_out_dir / member_path.name
                    with zf.open(member) as src, target_file.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted += 1
        else:
            for vid_file in src_path.rglob("*"):
                if vid_file.is_file() and vid_file.suffix.lower() in _VIDEO_EXTS:
                    if vid_file.name.startswith("._"):
                        continue
                    shutil.copy2(vid_file, spk_out_dir / vid_file.name)
                    extracted += 1
        counts[speaker_id] = extracted

    return counts


def _resolve_align_dir_for_speaker(
    speaker_id: str,
    video_stems: set[str],
    raw_align_dir: Path,
) -> Path | None:
    """Find the matching alignment directory for a video speaker.

    Public GRID corpus mirrors occasionally number speakers s10-s15 differently
    between video archives and alignments.zip; when exact-name matching does not
    cover the videos, resolve by maximum utterance-ID overlap.
    """
    direct = raw_align_dir / speaker_id
    if direct.is_dir():
        direct_stems = {p.stem for p in direct.glob("*.align")}
        if len(video_stems & direct_stems) >= max(1, int(0.5 * len(video_stems))):
            return direct

    if not raw_align_dir.exists() or not video_stems:
        return direct if direct.is_dir() else None

    best_dir: Path | None = None
    best_overlap = 0
    for candidate in raw_align_dir.iterdir():
        if not candidate.is_dir():
            continue
        cand_stems = {p.stem for p in candidate.glob("*.align")}
        overlap = len(video_stems & cand_stems)
        if overlap > best_overlap:
            best_overlap = overlap
            best_dir = candidate
    if best_dir is not None and best_overlap > 0:
        return best_dir
    return direct if direct.is_dir() else None


def build_manifest(config: ProjectConfig) -> pd.DataFrame:
    """Pair extracted video files with .align transcripts and write manifest CSV."""
    raw_dir = config.resolve_path(config.dataset.raw_dir)
    raw_align_dir = raw_dir / "alignments"
    raw_videos_dir = raw_dir / "videos"
    processed_dir = config.resolve_path(config.dataset.processed_dir)
    manifest_path = config.resolve_path(config.dataset.manifest_path)

    records: list[dict[str, Any]] = []
    if raw_videos_dir.exists():
        speaker_dirs = sorted(
            [p for p in raw_videos_dir.iterdir() if p.is_dir()],
            key=lambda p: _speaker_sort_key(p.name.lower()),
        )
        for spk_dir in speaker_dirs:
            speaker_id = spk_dir.name.lower()
            video_files = sorted(
                [p for p in spk_dir.iterdir() if p.is_file() and p.suffix.lower() in _VIDEO_EXTS],
                key=lambda p: p.stem,
            )
            video_stems = {p.stem for p in video_files}
            align_spk_dir = _resolve_align_dir_for_speaker(
                speaker_id, video_stems, raw_align_dir
            )
            if align_spk_dir is None:
                continue

            for vid_path in video_files:
                utt_id = vid_path.stem
                align_path = align_spk_dir / f"{utt_id}.align"
                if not align_path.exists():
                    continue
                transcript, _ = parse_align_file(align_path)
                if not transcript:
                    continue
                npy_path = processed_dir / speaker_id / f"{utt_id}.npy"
                records.append(
                    {
                        "sample_id": f"{speaker_id}/{utt_id}",
                        "speaker_id": speaker_id,
                        "align_speaker_id": align_spk_dir.name.lower(),
                        "utterance_id": utt_id,
                        "video_path": str(vid_path),
                        "align_path": str(align_path),
                        "processed_path": str(npy_path),
                        "is_preprocessed": npy_path.exists(),
                        "transcript": transcript,
                        "transcript_len": len(transcript),
                    }
                )

    df = pd.DataFrame(records)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_path, index=False)
    return df


def extract_grid_dataset(
    config: ProjectConfig,
    speakers: Sequence[str] | None = None,
    force: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Extract GRID alignments and speaker video archives, then build manifest."""
    source_dir = Path(config.dataset.source_dir)
    raw_dir = config.resolve_path(config.dataset.raw_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Dataset source directory not found: {source_dir}")

    align_count = _extract_alignments(source_dir, raw_dir / "alignments", force=force)
    video_counts = _extract_speaker_videos(
        source_dir, raw_dir / "videos", speakers=speakers, force=force
    )
    manifest_df = build_manifest(config)
    summary = {
        "alignments_available": align_count,
        "speakers_extracted": video_counts,
        "manifest_rows": len(manifest_df),
    }
    return summary, manifest_df


def build_speaker_splits(
    speakers: Sequence[str],
    preferred_test_speakers: Sequence[str] = ("s1", "s2", "s20", "s22"),
    preferred_val_speakers: Sequence[str] = ("s3", "s4"),
    val_speaker_ratio: float = 0.12,
    test_speaker_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Partition speakers into strictly disjoint train, val, and test sets."""
    unique_speakers = sorted({s.lower() for s in speakers}, key=_speaker_sort_key)
    n = len(unique_speakers)
    if n < 3:
        raise ValueError(
            f"At least 3 speakers are required for speaker-disjoint train/val/test splits, got {unique_speakers}"
        )

    rng = random.Random(seed)
    available = set(unique_speakers)

    if n >= 6:
        test_target = max(1, round(n * test_speaker_ratio))
        val_target = max(1, round(n * val_speaker_ratio))
        test_speakers = [s for s in preferred_test_speakers if s.lower() in available]
        test_speakers = [s.lower() for s in test_speakers[:test_target]]
        remaining = [s for s in unique_speakers if s not in set(test_speakers)]
        if len(test_speakers) < test_target:
            need = min(test_target - len(test_speakers), len(remaining) - 2)
            if need > 0:
                extra = rng.sample(remaining, need)
                test_speakers.extend(extra)
                remaining = [s for s in remaining if s not in set(extra)]

        val_speakers = [s.lower() for s in preferred_val_speakers if s.lower() in set(remaining)]
        val_speakers = val_speakers[:val_target]
        remaining = [s for s in remaining if s not in set(val_speakers)]
        if len(val_speakers) < val_target:
            need = min(val_target - len(val_speakers), len(remaining) - 1)
            if need > 0:
                extra = rng.sample(remaining, need)
                val_speakers.extend(extra)
                remaining = [s for s in remaining if s not in set(extra)]

        train_speakers = remaining
    else:
        shuffled = list(unique_speakers)
        rng.shuffle(shuffled)
        test_speakers = [shuffled[0]]
        val_speakers = [shuffled[1]]
        train_speakers = shuffled[2:]

    train_set = set(train_speakers)
    val_set = set(val_speakers)
    test_set = set(test_speakers)
    assert not (train_set & val_set), "Train and val speakers overlap!"
    assert not (train_set & test_set), "Train and test speakers overlap!"
    assert not (val_set & test_set), "Val and test speakers overlap!"

    return {
        "train_speakers": sorted(train_speakers, key=_speaker_sort_key),
        "val_speakers": sorted(val_speakers, key=_speaker_sort_key),
        "test_speakers": sorted(test_speakers, key=_speaker_sort_key),
        "disjoint_verified": True,
        "total_speakers": n,
    }


def save_speaker_splits(
    config: ProjectConfig,
    manifest_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Generate and persist speaker-disjoint splits from manifest speakers."""
    manifest_path = config.resolve_path(config.dataset.manifest_path)
    splits_path = config.resolve_path(config.dataset.splits_path)
    if manifest_df is None:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found at {manifest_path}")
        manifest_df = pd.read_csv(manifest_path)

    if manifest_df.empty:
        raise ValueError("Manifest is empty; extract at least 3 speakers first.")

    speakers = manifest_df["speaker_id"].astype(str).unique().tolist()
    splits = build_speaker_splits(
        speakers=speakers,
        preferred_test_speakers=config.dataset.preferred_test_speakers,
        preferred_val_speakers=config.dataset.preferred_val_speakers,
        val_speaker_ratio=config.dataset.val_speaker_ratio,
        test_speaker_ratio=config.dataset.test_speaker_ratio,
        seed=config.dataset.split_seed,
    )

    counts = {
        split_name: int(
            manifest_df["speaker_id"].isin(splits[f"{split_name}_speakers"]).sum()
        )
        for split_name in ("train", "val", "test")
    }
    splits["utterance_counts"] = counts
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def load_speaker_splits(config: ProjectConfig) -> dict[str, Any]:
    """Load persisted speaker splits and verify speaker disjointness."""
    splits_path = config.resolve_path(config.dataset.splits_path)
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits file not found at {splits_path}")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    train_s = set(splits["train_speakers"])
    val_s = set(splits["val_speakers"])
    test_s = set(splits["test_speakers"])
    if (train_s & val_s) or (train_s & test_s) or (val_s & test_s):
        raise ValueError("Invalid splits.json: speaker sets are not disjoint!")
    return splits


_WORKER_EXTRACTOR: Any = None


def _init_preprocess_worker(preprocess_dict: dict[str, Any], project_root: str) -> None:
    import atexit
    from lipread.config import PreprocessConfig
    from lipread.mouth_extractor import MouthExtractor

    global _WORKER_EXTRACTOR
    cfg = PreprocessConfig(**preprocess_dict)
    _WORKER_EXTRACTOR = MouthExtractor(cfg, project_root=project_root)
    atexit.register(_WORKER_EXTRACTOR.close)


def _run_preprocess_task(task: tuple[str, str, str]) -> tuple[str, str, str]:
    sample_id, video_path, out_path_str = task
    out_path = Path(out_path_str)
    try:
        result = _WORKER_EXTRACTOR.extract_from_video(video_path, render_overlays=False)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp.npy")
        with tmp_path.open("wb") as f:
            np.save(f, result.mouth_frames.astype(np.uint8))
        tmp_path.replace(out_path)
        return sample_id, "processed", ""
    except Exception as exc:
        return sample_id, "failed", str(exc)


def preprocess_dataset(
    config: ProjectConfig,
    extractor: Any | None = None,
    speakers: Sequence[str] | None = None,
    limit: int | None = None,
    force: bool = False,
    workers: int = 1,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Extract and cache mouth-ROI .npy clips for manifest utterances."""
    manifest_path = config.resolve_path(config.dataset.manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}")
    df = pd.read_csv(manifest_path)
    if df.empty:
        return {"processed": 0, "skipped": 0, "failed": 0, "total": 0}

    if speakers:
        spk_set = {s.lower() for s in speakers}
        df = df[df["speaker_id"].str.lower().isin(spk_set)].copy()
    if limit is not None and limit > 0:
        df = df.head(limit).copy()

    total = len(df)
    processed = 0
    skipped = 0
    failed = 0
    errors: list[dict[str, str]] = []
    pending_tasks: list[tuple[str, str, str]] = []

    done_count = 0
    for row in df.itertuples(index=False):
        out_path = Path(row.processed_path)
        sample_id = str(row.sample_id)
        if out_path.exists() and not force:
            skipped += 1
            done_count += 1
            if on_progress:
                on_progress(done_count, total, sample_id)
        else:
            pending_tasks.append((sample_id, str(row.video_path), str(out_path)))

    if pending_tasks:
        if workers <= 1:
            if extractor is None:
                from lipread.mouth_extractor import MouthExtractor

                with MouthExtractor(
                    config.preprocess, project_root=config.project_root
                ) as local_ext:
                    for sample_id, vid_path, out_path_str in pending_tasks:
                        out_path = Path(out_path_str)
                        try:
                            result = local_ext.extract_from_video(vid_path, render_overlays=False)
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            np.save(out_path, result.mouth_frames.astype(np.uint8))
                            processed += 1
                        except Exception as exc:
                            failed += 1
                            errors.append({"sample_id": sample_id, "error": str(exc)})
                        done_count += 1
                        if on_progress:
                            on_progress(done_count, total, sample_id)
            else:
                for sample_id, vid_path, out_path_str in pending_tasks:
                    out_path = Path(out_path_str)
                    try:
                        result = extractor.extract_from_video(vid_path, render_overlays=False)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        np.save(out_path, result.mouth_frames.astype(np.uint8))
                        processed += 1
                    except Exception as exc:
                        failed += 1
                        errors.append({"sample_id": sample_id, "error": str(exc)})
                    done_count += 1
                    if on_progress:
                        on_progress(done_count, total, sample_id)
        else:
            from lipread.mouth_extractor import ensure_landmarker_model

            # Download landmarker model once before spawning workers.
            ensure_landmarker_model(config.resolve_path(config.preprocess.landmarker_model_path))
            prep_dict = asdict(config.preprocess)
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_preprocess_worker,
                initargs=(prep_dict, config.project_root),
            ) as pool:
                futures = [pool.submit(_run_preprocess_task, t) for t in pending_tasks]
                for fut in as_completed(futures):
                    sample_id, status_str, err_msg = fut.result()
                    if status_str == "processed":
                        processed += 1
                    else:
                        failed += 1
                        errors.append({"sample_id": sample_id, "error": err_msg})
                    done_count += 1
                    if on_progress:
                        on_progress(done_count, total, sample_id)

    # Refresh manifest is_preprocessed column.
    build_manifest(config)
    return {
        "total": total,
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "errors": errors[:20],
    }


def normalize_mouth_clip(clip: np.ndarray, expected_channels: int = 1) -> torch.Tensor:
    """Convert uint8 (T, H, W) or (T, H, W, C) mouth clip to normalized float32 (C, T, H, W)."""
    arr = np.asarray(clip, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., np.newaxis]
    if arr.ndim != 4:
        raise ValueError(f"Expected 3D/4D mouth clip, got shape {arr.shape}")

    if expected_channels == 1 and arr.shape[-1] == 3:
        arr = (
            0.299 * arr[..., 0:1] + 0.587 * arr[..., 1:2] + 0.114 * arr[..., 2:3]
        )
    elif expected_channels == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    mean = float(arr.mean())
    std = float(arr.std())
    arr = (arr - mean) / (std + 1e-6)
    # (T, H, W, C) -> (C, T, H, W)
    tensor = torch.from_numpy(np.transpose(arr, (3, 0, 1, 2))).contiguous()
    return tensor


class LipReadDataset(Dataset):
    """PyTorch Dataset backed by preprocessed mouth-ROI .npy sequences."""

    def __init__(
        self,
        records: pd.DataFrame,
        expected_channels: int = 1,
        vocab: Vocab = DEFAULT_VOCAB,
        is_train: bool = False,
        horizontal_flip_prob: float = 0.5,
        temporal_mask_prob: float = 0.2,
        max_temporal_mask_frames: int = 4,
        brightness_jitter: float = 0.15,
    ) -> None:
        self.records = records.reset_index(drop=True)
        self.expected_channels = expected_channels
        self.vocab = vocab
        self.is_train = is_train
        self.horizontal_flip_prob = horizontal_flip_prob
        self.temporal_mask_prob = temporal_mask_prob
        self.max_temporal_mask_frames = max_temporal_mask_frames
        self.brightness_jitter = brightness_jitter

    def __len__(self) -> int:
        return len(self.records)

    def _augment(self, clip: torch.Tensor) -> torch.Tensor:
        # clip shape: (C, T, H, W)
        if self.horizontal_flip_prob > 0 and random.random() < self.horizontal_flip_prob:
            clip = torch.flip(clip, dims=[-1])
        if self.brightness_jitter > 0:
            scale = 1.0 + random.uniform(-self.brightness_jitter, self.brightness_jitter)
            clip = clip * scale
        t_len = clip.shape[1]
        if (
            self.temporal_mask_prob > 0
            and t_len > self.max_temporal_mask_frames + 2
            and random.random() < self.temporal_mask_prob
        ):
            mask_w = random.randint(1, self.max_temporal_mask_frames)
            start = random.randint(0, t_len - mask_w)
            clip[:, start : start + mask_w, :, :] = 0.0
        return clip

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.records.iloc[idx]
        arr = np.load(row["processed_path"])
        clip = normalize_mouth_clip(arr, expected_channels=self.expected_channels)
        if self.is_train:
            clip = self._augment(clip)

        transcript = str(row["transcript"])
        target = torch.tensor(self.vocab.encode(transcript), dtype=torch.long)
        return {
            "video": clip,  # (C, T, H, W)
            "video_length": clip.shape[1],
            "target": target,
            "target_length": len(target),
            "transcript": transcript,
            "sample_id": str(row["sample_id"]),
            "speaker_id": str(row["speaker_id"]),
        }


def collate_lipread_batch(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length (C, T, H, W) mouth sequences and pack CTC targets."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    max_t = max(item["video"].shape[1] for item in batch)
    c, _, h, w = batch[0]["video"].shape
    bsz = len(batch)

    videos = torch.zeros((bsz, c, max_t, h, w), dtype=torch.float32)
    video_lengths = torch.zeros((bsz,), dtype=torch.int64)
    target_chunks: list[torch.Tensor] = []
    target_lengths = torch.zeros((bsz,), dtype=torch.int64)
    transcripts: list[str] = []
    sample_ids: list[str] = []
    speaker_ids: list[str] = []

    for i, item in enumerate(batch):
        t_i = item["video_length"]
        videos[i, :, :t_i, :, :] = item["video"]
        video_lengths[i] = t_i
        target_chunks.append(item["target"])
        target_lengths[i] = item["target_length"]
        transcripts.append(item["transcript"])
        sample_ids.append(item["sample_id"])
        speaker_ids.append(item["speaker_id"])

    return {
        "videos": videos,
        "video_lengths": video_lengths,
        "targets": torch.cat(target_chunks, dim=0),
        "target_lengths": target_lengths,
        "transcripts": transcripts,
        "sample_ids": sample_ids,
        "speaker_ids": speaker_ids,
    }


def load_split_dataframes(
    config: ProjectConfig,
    require_preprocessed: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load train, val, and test manifest slices enforcing speaker disjointness."""
    manifest_path = config.resolve_path(config.dataset.manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}")
    df = pd.read_csv(manifest_path)
    if require_preprocessed:
        df = df[df["is_preprocessed"] == True].copy()  # noqa: E712

    splits = load_speaker_splits(config)
    return {
        "train": df[df["speaker_id"].isin(splits["train_speakers"])].reset_index(drop=True),
        "val": df[df["speaker_id"].isin(splits["val_speakers"])].reset_index(drop=True),
        "test": df[df["speaker_id"].isin(splits["test_speakers"])].reset_index(drop=True),
    }
