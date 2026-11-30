"""High-level orchestration service shared by CLI, FastAPI backend, and Streamlit UI."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from lipread.config import ProjectConfig, load_config
from lipread.dataset import (
    extract_grid_dataset,
    load_speaker_splits,
    normalize_mouth_clip,
    preprocess_dataset,
    save_speaker_splits,
    scan_dataset_status,
)
from lipread.decoder import ctc_greedy_decode_single, ctc_prefix_beam_search_single
from lipread.evaluator import evaluate_checkpoint, load_model_from_checkpoint
from lipread.metrics import sample_cer, sample_wer
from lipread.mouth_extractor import MouthExtractor
from lipread.vocab import DEFAULT_VOCAB

_HOME_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s'\"]+|/(?:Users|home)/[^/\s'\"]+)",
    flags=re.IGNORECASE,
)


def redact_local_paths(
    text: str,
    project_root: str | Path | None = None,
    source_dir: str | Path | None = None,
) -> str:
    """Strip host workspace, dataset, and user home directory paths from text."""
    if not text:
        return text
    cleaned = str(text)
    replacements: list[tuple[str, str]] = []
    if source_dir:
        src = str(source_dir)
        replacements.extend([(src, "<dataset>"), (src.replace("\\", "/"), "<dataset>")])
    if project_root:
        root = str(project_root)
        replacements.extend([(root, "<workspace>"), (root.replace("\\", "/"), "<workspace>")])
    for raw, token in replacements:
        if raw:
            cleaned = cleaned.replace(raw, token)
    cleaned = _HOME_PATH_RE.sub("<user-home>", cleaned)
    return cleaned


def _summarize_eval_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not payload:
        return None
    return {
        "greedy_cer": payload["greedy"]["cer"],
        "greedy_wer": payload["greedy"]["wer"],
        "beam_cer": payload["beam_search"]["cer"],
        "beam_wer": payload["beam_search"]["wer"],
        "num_samples": payload["num_samples"],
        "evaluated_speakers": payload["evaluated_speakers"],
    }


class LipReadService:
    """Thread-safe backend service for dataset prep, training control, evaluation, and inference."""

    def __init__(self, config_path: str | Path | None = None, project_root: str | Path | None = None) -> None:
        self.config = load_config(config_path=config_path, project_root=project_root)
        self._lock = threading.Lock()
        self._extractor_lock = threading.Lock()
        self._model_cache: dict[str, tuple[Any, ProjectConfig, torch.device, dict[str, Any]]] = {}
        self._extractor_cache: dict[tuple[Any, ...], MouthExtractor] = {}

    def close(self) -> None:
        """Release cached MediaPipe landmarker resources."""
        with self._extractor_lock:
            for ext in self._extractor_cache.values():
                ext.close()
            self._extractor_cache.clear()

    def reload_config(self, config_path: str | Path | None = None) -> ProjectConfig:
        self.config = load_config(
            config_path=config_path, project_root=self.config.project_root
        )
        return self.config

    def _sanitize_dataset_status(self, raw_status: dict[str, Any]) -> dict[str, Any]:
        clean = dict(raw_status)
        clean.pop("source_dir", None)
        clean["source_configured"] = bool(self.config.dataset.source_dir)
        return clean

    def _runs_root(self) -> Path:
        return self.config.resolve_path(self.config.train.runs_dir).resolve()

    def _validate_run_name(self, run_name: str) -> str:
        clean = run_name.strip()
        if not clean or Path(clean).name != clean or clean in {".", ".."}:
            raise ValueError("Invalid run name.")
        return clean

    def resolve_checkpoint_path(
        self,
        checkpoint_path: str | Path,
        *,
        restrict_to_runs: bool = False,
        must_exist: bool = True,
    ) -> Path:
        """Resolve run-relative or workspace checkpoint paths with optional runs/ confinement."""
        raw = str(checkpoint_path).strip()
        if not raw:
            raise ValueError("Checkpoint path cannot be empty.")

        runs_root = self._runs_root()
        project_root = Path(self.config.project_root).resolve()
        candidate = Path(raw)

        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            rel_runs = (runs_root / candidate).resolve()
            rel_proj = (project_root / candidate).resolve()
            if rel_runs.exists() or not raw.replace("\\", "/").startswith("runs/"):
                resolved = rel_runs if (rel_runs.exists() or not restrict_to_runs) else rel_proj
                if not rel_runs.exists() and rel_proj.exists():
                    resolved = rel_proj
            else:
                resolved = rel_proj

        if restrict_to_runs:
            try:
                resolved.relative_to(runs_root)
            except ValueError as exc:
                raise ValueError("Checkpoint path must reside inside the runs/ directory.") from exc

        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self._logical_checkpoint_id(resolved)}")
        return resolved

    def _logical_checkpoint_id(self, path: Path) -> str:
        runs_root = self._runs_root()
        try:
            return path.resolve().relative_to(runs_root).as_posix()
        except ValueError:
            return path.name

    def get_system_health(self) -> dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        vram_gb = (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if cuda_ok
            else None
        )
        dataset_status = self._sanitize_dataset_status(
            scan_dataset_status(self.config).to_dict()
        )
        runs = self.list_runs()
        return {
            "status": "ok",
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "gpu_vram_gb": vram_gb,
            "cpu_count": os.cpu_count(),
            "dataset": dataset_status,
            "num_runs": len(runs),
        }

    def get_dataset_overview(self) -> dict[str, Any]:
        status = self._sanitize_dataset_status(
            scan_dataset_status(self.config).to_dict()
        )
        splits = None
        try:
            splits = load_speaker_splits(self.config)
        except FileNotFoundError:
            splits = None
        manifest_path = self.config.resolve_path(self.config.dataset.manifest_path)
        manifest_summary: dict[str, Any] = {"exists": manifest_path.exists()}
        if manifest_path.exists():
            try:
                df = pd.read_csv(manifest_path)
                manifest_summary.update(
                    {
                        "total_rows": int(len(df)),
                        "preprocessed_rows": int(df["is_preprocessed"].sum()) if "is_preprocessed" in df else 0,
                        "speakers": sorted(df["speaker_id"].astype(str).unique().tolist()) if not df.empty else [],
                    }
                )
            except Exception as exc:
                manifest_summary["error"] = redact_local_paths(
                    str(exc), self.config.project_root, self.config.dataset.source_dir
                )
        return {
            "source_status": status,
            "splits": splits,
            "manifest": manifest_summary,
        }

    def prepare_dataset(
        self,
        extract: bool = True,
        build_splits: bool = True,
        preprocess: bool = True,
        speakers: Sequence[str] | None = None,
        limit: int | None = None,
        force: bool = False,
        workers: int = 1,
        landmark_stride: int = 1,
        on_progress: Any = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        manifest_df = None
        if extract:
            summary, manifest_df = extract_grid_dataset(
                self.config, speakers=speakers, force=force
            )
            out["extract"] = summary
        if build_splits:
            out["splits"] = save_speaker_splits(self.config, manifest_df=manifest_df)
        if preprocess:
            prep_cfg = replace(self.config, preprocess=replace(self.config.preprocess, landmark_stride=landmark_stride))
            out["preprocess"] = preprocess_dataset(
                prep_cfg,
                speakers=speakers,
                limit=limit,
                force=force,
                workers=workers,
                on_progress=on_progress,
            )
        return out

    def list_runs(self) -> list[dict[str, Any]]:
        runs_dir = self._runs_root()
        if not runs_dir.exists():
            return []
        runs: list[dict[str, Any]] = []
        for entry in sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not entry.is_dir():
                continue
            status_file = entry / "status.json"
            history_file = entry / "history.json"
            test_file = entry / "test_metrics.json"
            val_file = entry / "val_metrics.json"
            best_ckpt = entry / "best.pt"
            last_ckpt = entry / "last.pt"

            status = (
                json.loads(status_file.read_text(encoding="utf-8"))
                if status_file.exists()
                else {"status": "unknown"}
            )
            history = (
                json.loads(history_file.read_text(encoding="utf-8"))
                if history_file.exists()
                else []
            )
            test_metrics = (
                json.loads(test_file.read_text(encoding="utf-8"))
                if test_file.exists()
                else None
            )
            val_metrics = (
                json.loads(val_file.read_text(encoding="utf-8"))
                if val_file.exists()
                else None
            )
            best_id = f"{entry.name}/best.pt" if best_ckpt.exists() else None
            last_id = f"{entry.name}/last.pt" if last_ckpt.exists() else None
            runs.append(
                {
                    "run_name": entry.name,
                    "best_checkpoint": best_id,
                    "last_checkpoint": last_id,
                    "status": status,
                    "epochs_logged": len(history),
                    "latest_epoch": history[-1] if history else None,
                    "test_metrics": _summarize_eval_payload(test_metrics),
                    "val_metrics": _summarize_eval_payload(val_metrics),
                }
            )
        return runs

    def get_run_details(self, run_name: str) -> dict[str, Any]:
        safe_name = self._validate_run_name(run_name)
        run_dir = self._runs_root() / safe_name
        if not run_dir.exists():
            raise FileNotFoundError(f"Run '{safe_name}' not found")

        def _read_opt(name: str, default: Any = None) -> Any:
            p = run_dir / name
            if not p.exists():
                return default
            return json.loads(p.read_text(encoding="utf-8"))

        run_config = _read_opt("run_config.json", {})
        if isinstance(run_config, dict):
            cfg_block = dict(run_config.get("config") or {})
            if "dataset" in cfg_block and isinstance(cfg_block["dataset"], dict):
                ds_block = dict(cfg_block["dataset"])
                ds_block.pop("source_dir", None)
                cfg_block["dataset"] = ds_block
            cfg_block.pop("project_root", None)
            run_config = {**run_config, "config": cfg_block}

        log_path = run_dir / "train.log"
        log_tail = ""
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            log_tail = redact_local_paths(
                "\n".join(lines[-80:]),
                self.config.project_root,
                self.config.dataset.source_dir,
            )

        return {
            "run_name": safe_name,
            "best_checkpoint": f"{safe_name}/best.pt" if (run_dir / "best.pt").exists() else None,
            "last_checkpoint": f"{safe_name}/last.pt" if (run_dir / "last.pt").exists() else None,
            "run_config": run_config,
            "status": _read_opt("status.json", {}),
            "history": _read_opt("history.json", []),
            "test_metrics": _read_opt("test_metrics.json", None),
            "val_metrics": _read_opt("val_metrics.json", None),
            "log_tail": log_tail,
        }

    def get_run_predictions(
        self, run_name: str, split: str = "test", limit: int | None = 500
    ) -> list[dict[str, Any]]:
        """Load per-utterance predictions for a run/split without exposing local disk paths."""
        safe_name = self._validate_run_name(run_name)
        if split not in {"test", "val"}:
            raise ValueError("Split must be 'test' or 'val'.")
        csv_path = self._runs_root() / safe_name / f"{split}_predictions.csv"
        if not csv_path.exists():
            return []
        df = pd.read_csv(csv_path)
        drop_cols = [c for c in ("video_path", "align_path", "processed_path") if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        if limit is not None and limit > 0:
            df = df.head(limit)
        return df.to_dict(orient="records")

    def list_unseen_samples(
        self,
        split: str = "all",
        search: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List unseen val/test dataset samples safely without exposing host file paths."""
        manifest_path = self.config.resolve_path(self.config.dataset.manifest_path)
        if not manifest_path.exists():
            return []
        df = pd.read_csv(manifest_path)
        if df.empty:
            return []

        split_map: dict[str, str] = {}
        try:
            splits = load_speaker_splits(self.config)
            for spk in splits.get("val_speakers", []):
                split_map[str(spk)] = "val"
            for spk in splits.get("test_speakers", []):
                split_map[str(spk)] = "test"
        except FileNotFoundError:
            pass

        if split_map:
            df = df[df["speaker_id"].astype(str).isin(split_map.keys())].copy()
            df["split"] = df["speaker_id"].astype(str).map(split_map)
        else:
            df = df.copy()
            df["split"] = "unseen"

        if split in {"val", "test"}:
            df = df[df["split"] == split]
        if search and search.strip():
            q = search.strip().lower()
            mask = (
                df["sample_id"].astype(str).str.lower().str.contains(q, regex=False)
                | df["transcript"].astype(str).str.lower().str.contains(q, regex=False)
            )
            df = df[mask]
        if limit > 0:
            df = df.head(limit)

        keep_cols = ["sample_id", "speaker_id", "utterance_id", "split", "transcript"]
        if "is_preprocessed" in df.columns:
            keep_cols.append("is_preprocessed")
        return df[keep_cols].to_dict(orient="records")

    def get_sample_video_bytes(self, sample_id: str) -> bytes:
        """Read video bytes for a manifest sample ID without exposing disk path to callers."""
        manifest_path = self.config.resolve_path(self.config.dataset.manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError("Dataset manifest is not available.")
        df = pd.read_csv(manifest_path)
        matches = df[df["sample_id"].astype(str) == sample_id]
        if matches.empty:
            raise FileNotFoundError(f"Sample '{sample_id}' not found.")
        video_path = Path(str(matches.iloc[0]["video_path"]))
        if not video_path.exists():
            raise FileNotFoundError(f"Video asset for '{sample_id}' is missing.")
        return video_path.read_bytes()

    def predict_dataset_sample(
        self,
        sample_id: str,
        checkpoint_path: str | Path,
        beam_width: int = 10,
        device_str: str | None = None,
        include_visuals: bool = True,
    ) -> dict[str, Any]:
        """Run silent lip reading on a manifest sample_id without exposing file paths to callers."""
        manifest_path = self.config.resolve_path(self.config.dataset.manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError("Dataset manifest is not available.")
        df = pd.read_csv(manifest_path)
        matches = df[df["sample_id"].astype(str) == sample_id]
        if matches.empty:
            raise FileNotFoundError(f"Sample '{sample_id}' not found.")
        row = matches.iloc[0]
        return self.predict_video(
            video_path=str(row["video_path"]),
            checkpoint_path=checkpoint_path,
            beam_width=beam_width,
            device_str=device_str,
            include_visuals=include_visuals,
            reference_text=str(row["transcript"]),
        )

    def start_training_subprocess(
        self,
        run_name: str | None = None,
        epochs: int | None = None,
        batch_size: int | None = None,
        learning_rate: float | None = None,
        scheduler: str | None = None,
        use_amp: bool = True,
        device_str: str | None = None,
        resume_from: str | None = None,
    ) -> dict[str, Any]:
        run_id = self._validate_run_name(
            run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        run_dir = self._runs_root() / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        log_file = run_dir / "train.log"

        script_path = Path(self.config.project_root) / "scripts" / "train.py"
        cmd = [sys.executable, str(script_path), "--run-name", run_id]
        if epochs is not None:
            cmd.extend(["--epochs", str(epochs)])
        if batch_size is not None:
            cmd.extend(["--batch-size", str(batch_size)])
        if learning_rate is not None:
            cmd.extend(["--lr", str(learning_rate)])
        if scheduler:
            cmd.extend(["--scheduler", str(scheduler)])
        if not use_amp:
            cmd.append("--no-amp")
        if device_str:
            cmd.extend(["--device", device_str])
        if resume_from:
            resolved_resume = self.resolve_checkpoint_path(
                resume_from, restrict_to_runs=True, must_exist=True
            )
            cmd.extend(["--resume-from", str(resolved_resume)])

        log_handle = log_file.open("w", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=self.config.project_root,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
        finally:
            log_handle.close()
        return {
            "run_name": run_id,
            "pid": proc.pid,
            "status": "started",
        }

    def stop_training_run(self, run_name: str) -> dict[str, str]:
        safe_name = self._validate_run_name(run_name)
        run_dir = self._runs_root() / safe_name
        if not run_dir.exists():
            raise FileNotFoundError(f"Run '{safe_name}' not found")
        stop_file = run_dir / "STOP"
        stop_file.write_text("stop", encoding="utf-8")
        return {"run_name": safe_name, "status": "stop_requested"}

    def _get_cached_model(
        self,
        checkpoint_path: str | Path,
        device_str: str | None = None,
    ) -> tuple[Any, ProjectConfig, torch.device, dict[str, Any]]:
        resolved = str(Path(checkpoint_path).resolve())
        cache_key = f"{resolved}::{device_str or 'auto'}"
        with self._lock:
            if cache_key not in self._model_cache:
                self._model_cache[cache_key] = load_model_from_checkpoint(
                    resolved,
                    device_str=device_str,
                    project_root=self.config.project_root,
                )
            return self._model_cache[cache_key]

    def _get_cached_extractor(self, preprocess_cfg: Any) -> MouthExtractor:
        key = (
            preprocess_cfg.mouth_height,
            preprocess_cfg.mouth_width,
            preprocess_cfg.channels,
            preprocess_cfg.align_rotation,
            preprocess_cfg.allow_center_fallback,
            preprocess_cfg.landmark_stride,
        )
        if key not in self._extractor_cache:
            self._extractor_cache[key] = MouthExtractor(
                preprocess_cfg, project_root=self.config.project_root
            )
        return self._extractor_cache[key]

    def evaluate_run(
        self,
        checkpoint_path: str | Path,
        split: str = "test",
        beam_width: int = 10,
        run_beam_search: bool = True,
        device_str: str | None = None,
    ) -> dict[str, Any]:
        resolved_ckpt = self.resolve_checkpoint_path(
            checkpoint_path, restrict_to_runs=False, must_exist=True
        )
        out = evaluate_checkpoint(
            checkpoint_path=resolved_ckpt,
            config=self.config,
            split=split,
            beam_width=beam_width,
            run_beam_search=run_beam_search,
            device_str=device_str,
        )
        out["checkpoint"] = self._logical_checkpoint_id(resolved_ckpt)
        return out

    def predict_video(
        self,
        video_path: str | Path,
        checkpoint_path: str | Path,
        beam_width: int = 10,
        device_str: str | None = None,
        include_visuals: bool = True,
        reference_text: str | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end silent lip-reading inference on a video file."""
        t0 = time.perf_counter()
        resolved_ckpt = self.resolve_checkpoint_path(
            checkpoint_path, restrict_to_runs=False, must_exist=True
        )
        model, ckpt_cfg, device, ckpt_meta = self._get_cached_model(
            resolved_ckpt, device_str=device_str
        )

        preprocess_cfg = replace(
            ckpt_cfg.preprocess, channels=ckpt_cfg.model.in_channels
        )

        t_ext_start = time.perf_counter()
        with self._extractor_lock:
            extractor = self._get_cached_extractor(preprocess_cfg)
            ext_res = extractor.extract_from_video(
                video_path, render_overlays=include_visuals
            )
        ext_ms = (time.perf_counter() - t_ext_start) * 1000.0

        clip = normalize_mouth_clip(
            ext_res.mouth_frames, expected_channels=ckpt_cfg.model.in_channels
        )
        t_len = clip.shape[1]
        x = clip.unsqueeze(0).to(device)
        lengths = torch.tensor([t_len], dtype=torch.int64, device=device)

        t_inf_start = time.perf_counter()
        with torch.no_grad():
            log_probs, out_lengths = model(x, lengths)
        inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

        t_dec_start = time.perf_counter()
        lp_2d = log_probs[0, : int(out_lengths[0])].detach().cpu()
        greedy_info = ctc_greedy_decode_single(lp_2d, vocab=DEFAULT_VOCAB)
        beam_text, beam_score = ctc_prefix_beam_search_single(
            lp_2d, beam_width=beam_width, vocab=DEFAULT_VOCAB
        )
        dec_ms = (time.perf_counter() - t_dec_start) * 1000.0

        eval_vs_ref = None
        if reference_text:
            g_cer = sample_cer(reference_text, greedy_info.collapsed_text)
            g_wer = sample_wer(reference_text, greedy_info.collapsed_text)
            b_cer = sample_cer(reference_text, beam_text)
            b_wer = sample_wer(reference_text, beam_text)
            eval_vs_ref = {
                "reference": reference_text,
                "greedy_cer": g_cer.error_rate,
                "greedy_wer": g_wer.error_rate,
                "beam_cer": b_cer.error_rate,
                "beam_wer": b_wer.error_rate,
            }

        probs_matrix = torch.exp(lp_2d).numpy()
        result: dict[str, Any] = {
            "checkpoint": self._logical_checkpoint_id(resolved_ckpt),
            "checkpoint_epoch": int(ckpt_meta.get("epoch", 0)),
            "device": str(device),
            "greedy_text": greedy_info.collapsed_text,
            "beam_text": beam_text,
            "beam_score": round(beam_score, 4),
            "mean_frame_confidence": round(
                float(np.mean(greedy_info.frame_confidences))
                if greedy_info.frame_confidences
                else 0.0,
                4,
            ),
            "frame_labels": greedy_info.frame_labels,
            "frame_confidences": [round(c, 4) for c in greedy_info.frame_confidences],
            "extraction": ext_res.metadata.to_dict(),
            "reference_eval": eval_vs_ref,
            "timings_ms": {
                "extraction": round(ext_ms, 2),
                "inference": round(inf_ms, 2),
                "decoding": round(dec_ms, 2),
                "total": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }
        if include_visuals:
            result["probs_matrix"] = probs_matrix
            result["overlay_frames"] = ext_res.overlay_frames
            result["mouth_rgb_frames"] = ext_res.mouth_rgb_frames
        return result
