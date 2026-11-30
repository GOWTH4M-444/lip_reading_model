"""Configuration dataclasses and YAML loader for lipread."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Any
import yaml


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


@dataclass
class DatasetConfig:
    source_dir: str = field(
        default_factory=lambda: os.environ.get("LIPREAD_SOURCE_DIR", "data/source")
    )
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    manifest_path: str = "data/manifest.csv"
    splits_path: str = "data/splits.json"
    preferred_test_speakers: list[str] = field(
        default_factory=lambda: ["s1", "s2", "s20", "s22"]
    )
    preferred_val_speakers: list[str] = field(default_factory=lambda: ["s3", "s4"])
    val_speaker_ratio: float = 0.12
    test_speaker_ratio: float = 0.15
    split_seed: int = 42


@dataclass
class PreprocessConfig:
    mouth_height: int = 50
    mouth_width: int = 100
    channels: int = 1
    max_frames: int = 150
    fps: int = 25
    margin_x: float = 0.25
    margin_y: float = 0.45
    smoothing_alpha: float = 0.65
    align_rotation: bool = True
    landmark_stride: int = 1
    landmarker_model_path: str = "models/assets/face_landmarker.task"
    allow_center_fallback: bool = True


@dataclass
class ModelConfig:
    in_channels: int = 1
    cnn_channels: list[int] = field(default_factory=lambda: [32, 64, 96])
    cnn_dropout: float = 0.2
    spatial_pool_size: list[int] = field(default_factory=lambda: [3, 6])
    proj_dim: int = 256
    lstm_hidden_size: int = 256
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.3
    bidirectional: bool = True


@dataclass
class TrainConfig:
    runs_dir: str = "runs"
    batch_size: int = 16
    num_workers: int = 0
    epochs: int = 40
    learning_rate: float = 8e-4
    scheduler_type: str = "onecycle"
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    use_amp: bool = True
    seed: int = 42
    horizontal_flip_prob: float = 0.5
    temporal_mask_prob: float = 0.2
    max_temporal_mask_frames: int = 4
    brightness_jitter: float = 0.15
    early_stopping_patience: int = 10


@dataclass
class DecodeConfig:
    beam_width: int = 10


@dataclass
class ProjectConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    project_root: str = field(default_factory=lambda: str(get_project_root()))

    def resolve_path(self, path_str: str) -> Path:
        """Resolve relative paths against project_root while preserving absolute paths."""
        path = Path(path_str)
        if path.is_absolute():
            return path
        return Path(self.project_root) / path

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls: type[Any], values: dict[str, Any] | None) -> Any:
    if not values:
        return cls()
    valid = {f.name: f for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in values.items() if k in valid}
    return cls(**filtered)


def load_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> ProjectConfig:
    """Load YAML configuration file and return a resolved ProjectConfig."""
    root = Path(project_root).resolve() if project_root else get_project_root()
    if config_path is None:
        candidate = root / "configs" / "default.yaml"
        config_path = candidate if candidate.exists() else None

    raw: dict[str, Any] = {}
    if config_path is not None:
        cfg_file = Path(config_path)
        if cfg_file.exists():
            with cfg_file.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

    dataset_cfg = _merge_dataclass(DatasetConfig, raw.get("dataset"))
    env_source = os.environ.get("LIPREAD_SOURCE_DIR")
    if env_source:
        dataset_cfg.source_dir = env_source

    return ProjectConfig(
        dataset=dataset_cfg,
        preprocess=_merge_dataclass(PreprocessConfig, raw.get("preprocess")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        train=_merge_dataclass(TrainConfig, raw.get("train")),
        decode=_merge_dataclass(DecodeConfig, raw.get("decode")),
        project_root=str(root),
    )


def config_from_dict(data: dict[str, Any], project_root: str | Path | None = None) -> ProjectConfig:
    """Construct a ProjectConfig from a serialized dictionary."""
    root = Path(project_root).resolve() if project_root else Path(
        data.get("project_root", get_project_root())
    )
    return ProjectConfig(
        dataset=_merge_dataclass(DatasetConfig, data.get("dataset")),
        preprocess=_merge_dataclass(PreprocessConfig, data.get("preprocess")),
        model=_merge_dataclass(ModelConfig, data.get("model")),
        train=_merge_dataclass(TrainConfig, data.get("train")),
        decode=_merge_dataclass(DecodeConfig, data.get("decode")),
        project_root=str(root),
    )
