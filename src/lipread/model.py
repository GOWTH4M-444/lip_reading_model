"""3D CNN + 2-layer Bidirectional LSTM + CTC network for silent lip reading."""

from __future__ import annotations

from contextlib import nullcontext
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lipread.config import ModelConfig
from lipread.vocab import VOCAB_SIZE


class SpatioTemporalConvBlock(nn.Module):
    """3D convolutional block preserving temporal dimension T while pooling spatially."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int, int],
        stride: tuple[int, int, int],
        padding: tuple[int, int, int],
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.norm = nn.BatchNorm3d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout3d(p=dropout) if dropout > 0.0 else nn.Identity()
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        return self.pool(x)


class LipReadNet(nn.Module):
    """3D CNN frontend + 2-layer bidirectional LSTM + CTC log-prob head.

    Expected input shape: (B, C, T, H, W).
    Output shape: log_probs (B, T, vocab_size), lengths (B,).
    """

    def __init__(
        self,
        config: ModelConfig | None = None,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        super().__init__()
        cfg = config or ModelConfig()
        self.config = cfg
        self.vocab_size = vocab_size

        c1, c2, c3 = cfg.cnn_channels
        self.frontend = nn.Sequential(
            SpatioTemporalConvBlock(
                in_channels=cfg.in_channels,
                out_channels=c1,
                kernel_size=(3, 5, 5),
                stride=(1, 2, 2),
                padding=(1, 2, 2),
                dropout=cfg.cnn_dropout,
            ),
            SpatioTemporalConvBlock(
                in_channels=c1,
                out_channels=c2,
                kernel_size=(3, 5, 5),
                stride=(1, 1, 1),
                padding=(1, 2, 2),
                dropout=cfg.cnn_dropout,
            ),
            SpatioTemporalConvBlock(
                in_channels=c2,
                out_channels=c3,
                kernel_size=(3, 3, 3),
                stride=(1, 1, 1),
                padding=(1, 1, 1),
                dropout=cfg.cnn_dropout,
            ),
        )

        pool_h, pool_w = cfg.spatial_pool_size
        self.spatial_pool = nn.AdaptiveAvgPool2d((pool_h, pool_w))
        flat_dim = c3 * pool_h * pool_w

        self.frame_proj = nn.Sequential(
            nn.Linear(flat_dim, cfg.proj_dim),
            nn.LayerNorm(cfg.proj_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=cfg.cnn_dropout),
        )

        lstm_dropout = cfg.lstm_dropout if cfg.lstm_num_layers > 1 else 0.0
        self.rnn = nn.LSTM(
            input_size=cfg.proj_dim,
            hidden_size=cfg.lstm_hidden_size,
            num_layers=cfg.lstm_num_layers,
            bidirectional=cfg.bidirectional,
            batch_first=True,
            dropout=lstm_dropout,
        )
        rnn_out_dim = cfg.lstm_hidden_size * (2 if cfg.bidirectional else 1)
        self.post_rnn_norm = nn.LayerNorm(rnn_out_dim)
        self.post_rnn_drop = nn.Dropout(p=cfg.lstm_dropout)
        self.classifier = nn.Linear(rnn_out_dim, vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (log_probs [B, T, V], out_lengths [B])."""
        if x.ndim != 5:
            raise ValueError(
                f"Expected 5D tensor (B, C, T, H, W), got shape {tuple(x.shape)}"
            )
        batch_size, _, t_steps, _, _ = x.shape

        # Spatiotemporal 3D CNN preserves temporal dimension T.
        feat = self.frontend(x)  # (B, C3, T, H', W')
        b, c, t, h, w = feat.shape
        feat = feat.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        feat = self.spatial_pool(feat)
        feat = feat.reshape(b, t, -1)
        feat = self.frame_proj(feat)  # (B, T, proj_dim)

        # PyTorch 2.14+cu130 with cuDNN 9.24 on Windows aborts (0xC0000409) at process
        # teardown after running large cuDNN BiLSTMs; PyTorch's native CUDA RNN kernels
        # avoid the crash while keeping Conv3d on cuDNN.
        rnn_ctx = (
            torch.backends.cudnn.flags(enabled=False)
            if (x.is_cuda and os.name == "nt")
            else nullcontext()
        )
        with rnn_ctx:
            if lengths is not None:
                lengths_cpu = lengths.detach().to("cpu", dtype=torch.int64).clamp(min=1, max=t_steps)
                packed = nn.utils.rnn.pack_padded_sequence(
                    feat, lengths_cpu, batch_first=True, enforce_sorted=False
                )
                rnn_out, _ = self.rnn(packed)
                seq_out, _ = nn.utils.rnn.pad_packed_sequence(
                    rnn_out, batch_first=True, total_length=t_steps
                )
                out_lengths = lengths_cpu.to(x.device)
            else:
                seq_out, _ = self.rnn(feat)
                out_lengths = torch.full(
                    (batch_size,), t_steps, dtype=torch.int64, device=x.device
                )

        seq_out = self.post_rnn_drop(self.post_rnn_norm(seq_out))
        logits = self.classifier(seq_out)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs, out_lengths

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def architecture_summary(self) -> dict[str, Any]:
        return {
            "name": "LipReadNet (3D CNN + 2-Layer BiLSTM + CTC)",
            "in_channels": self.config.in_channels,
            "cnn_channels": list(self.config.cnn_channels),
            "spatial_pool_size": list(self.config.spatial_pool_size),
            "proj_dim": self.config.proj_dim,
            "lstm_hidden_size": self.config.lstm_hidden_size,
            "lstm_num_layers": self.config.lstm_num_layers,
            "bidirectional": self.config.bidirectional,
            "vocab_size": self.vocab_size,
            "parameters": self.count_parameters(),
        }
