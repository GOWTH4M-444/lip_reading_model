<div align="center">

# LipRead Evaluation Artifacts & Model Report

**`Run: grid_v1` · `Epoch 4 Best Checkpoint` · `7,000 Clips` · `Zero Audio`**

[Animated Showcase](#animated-unseen-speaker-sample-showcase) · [Diagram Artifacts](#verified-diagram-artifacts) · [Model Card](#model-card-lipreadnet) · [Epoch History](#epoch-by-epoch-training-history-grid_v1) · [Main README](../README.md)

</div>

![LipRead Animatic Pipeline](artifacts/hero_pipeline_animatic.gif)

This directory stores verified SVG/HTML diagram artifacts (`diagram-design` workflow) and animated sample input/output GIFs (`scripts/generate_readme_gifs.py`) alongside the full evaluation tables for run **`grid_v1`**.

---

## Animated Unseen-Speaker Sample Showcase

| Sample (`Split`) | Silent Video Input | Observed CTC Output (`best.pt`) | Metrics (`Beam w=10`) |
|---|---|---|---|
| `s1/lbak1s` (`Test · s1`) | ![s1/lbak1s input](artifacts/s1_lbak1s_input.gif) | ![s1/lbak1s output](artifacts/s1_lbak1s_output.gif) | CER `22.73%` · WER `33.33%` |
| `s1/lrar1s` (`Test · s1`) | ![s1/lrar1s input](artifacts/s1_lrar1s_input.gif) | ![s1/lrar1s output](artifacts/s1_lrar1s_output.gif) | CER `23.81%` · WER `50.00%` |
| `s15/lgak5s` (`Val · s15`) | ![s15/lgak5s input](artifacts/s15_lgak5s_input.gif) | ![s15/lgak5s output](artifacts/s15_lgak5s_output.gif) | CER `20.83%` · WER `33.33%` |
| `s1/bbaf2n` (`Test · s1`) | ![s1/bbaf2n input](artifacts/s1_bbaf2n_input.gif) | ![s1/bbaf2n output](artifacts/s1_bbaf2n_output.gif) | CER `57.14%` · WER `83.33%` |

---

## Verified Diagram Artifacts

| Artifact | Vector (SVG) | Interactive (HTML) | Description |
|---|---|---|---|
| Animatic Pipeline Trace | — | [architecture_animatic.html](diagrams/architecture_animatic.html) | Step-by-step animated execution flow (`Play / Pause / Step`) |
| System Architecture | [architecture.svg](diagrams/architecture.svg) | [architecture.html](diagrams/architecture.html) | Silent ingest, MediaPipe mouth ROI (`50x100`), 3D CNN + 2-Layer BiLSTM + CTC |
| Training Convergence | [training_curves.svg](diagrams/training_curves.svg) | [training_curves.html](diagrams/training_curves.html) | Validation CER & WER progression across epochs `1–10` with Best E4 callout |
| Unseen Evaluation | [unseen_evaluation.svg](diagrams/unseen_evaluation.svg) | [unseen_evaluation.html](diagrams/unseen_evaluation.html) | Paired Validation (`s15`) vs Test (`s1`) Greedy & Beam (`w=10`) benchmark |
| Edit Breakdown | [edit_breakdown.svg](diagrams/edit_breakdown.svg) | [edit_breakdown.html](diagrams/edit_breakdown.html) | Character & Word Substitution / Deletion / Insertion composition on unseen `s1` |
| Sentence Slot Accuracy | [slot_accuracy.svg](diagrams/slot_accuracy.svg) | [slot_accuracy.html](diagrams/slot_accuracy.html) | Exact word recognition accuracy across the 6 GRID sentence positions |

![LipRead Architecture](diagrams/architecture.svg)
![Training Convergence](diagrams/training_curves.svg)
![Unseen Evaluation](diagrams/unseen_evaluation.svg)
![Edit Error Breakdown](diagrams/edit_breakdown.svg)
![Sentence Slot Accuracy](diagrams/slot_accuracy.svg)

---

## Model Card (`LipReadNet`)

- **Task**: Sequence-to-text silent video lip reading (mouth frames in, characters out, zero audio)
- **Input Tensor**: `(B, 1, T, 50, 100)` standardized grayscale mouth ROI crops (`fps=25`, `max_frames=150`)
- **Visual Frontend**: `3 x SpatioTemporalConvBlock` with channels `[32, 64, 96]` preserving sequence length `T`
- **Spatial Compression & Projection**: `AdaptiveAvgPool3d((T, 3, 6))` -> `Linear(1728 -> 256)` + `LayerNorm` + `SiLU` + `Dropout(0.2)`
- **Temporal Sequence Encoder**: `2-Layer Bidirectional LSTM` (`hidden_size=256` per direction -> `512` features/frame, `dropout=0.3`)
- **CTC Head**: `Linear(512 -> 28)` + `log_softmax` over `<blank>`, `a–z`, and `' '`
- **Trainable Parameters**: `3,410,428`

---

## Speaker-Disjoint Dataset Protocol

- **Train (`5,000` utterances)**: `s9`, `s10`, `s11`, `s12`, `s13`
- **Validation (`1,000` utterances, unseen)**: `s15`
- **Test (`1,000` utterances, unseen)**: `s1`
- **Verification**: `disjoint_verified = true` (zero speaker overlap across train, val, and test)

---

## Epoch-by-Epoch Training History (`grid_v1`)

Trained on CUDA GPU with mixed precision (AMP fp16), `batch_size=16`, and `OneCycleLR` (`max_lr=0.0008`). Best checkpoint (`runs/grid_v1/best.pt`, logged in [status.json](artifacts/metrics/status.json)) selected at Epoch 4 by validation CER (`56.15%`).

| Epoch | Train CTC Loss | Val CTC Loss | Val CER | Val WER | Learning Rate | Epoch Time | Best |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2.7217 | 2.2837 | 87.74% | 99.90% | 0.000222 | 197.1s | Yes |
| 2 | 1.8034 | 1.4483 | 62.88% | 95.80% | 0.000607 | 266.0s | Yes |
| 3 | 1.5594 | 1.4284 | 62.78% | 99.80% | 0.000800 | 299.5s | Yes |
| 4 | 1.4859 | 1.3243 | **56.15%** | **86.80%** | 0.000793 | 155.0s | **Yes** |
| 5 | 1.3695 | 1.3074 | 58.13% | 95.28% | 0.000773 | 143.6s | — |
| 6 | 1.3213 | 1.2921 | 59.33% | 95.25% | 0.000740 | 132.4s | — |
| 7 | 1.3043 | 1.2770 | 58.12% | 94.97% | 0.000696 | 128.4s | — |
| 8 | 1.6504 | 1.3545 | 59.38% | 100.00% | 0.000641 | 132.2s | — |
| 9 | 1.3581 | 1.3067 | 59.32% | 91.62% | 0.000579 | 129.2s | — |
| 10 | 1.3276 | 1.2921 | 59.25% | 100.00% | 0.000510 | 128.6s | — |

---

## Unseen-Speaker Edit Breakdown (`best.pt`, Epoch 4)

| Split | Speaker | Clips | Decoder | CER | WER | Char Edits (`S / D / I` of `ref_len`) | Word Edits (`S / D / I` of `ref_len`) |
|---|---|---:|---|---:|---:|---|---|
| Validation | `s15` | 1,000 | Greedy | 56.15% | 86.80% | `9753 / 3960 / 190` of `24762` | `5208 / 0 / 0` of `6000` |
| Validation | `s15` | 1,000 | Beam (`w=10`) | 56.14% | 86.80% | `9751 / 3961 / 190` of `24762` | `5208 / 0 / 0` of `6000` |
| Test | `s1` | 1,000 | Greedy | 56.18% | 86.85% | `9778 / 3946 / 186` of `24758` | `5211 / 0 / 0` of `6000` |
| Test | `s1` | 1,000 | Beam (`w=10`) | 56.18% | 86.85% | `9778 / 3946 / 186` of `24758` | `5211 / 0 / 0` of `6000` |

---

## Reproducing Artifacts

```powershell
.\.venv\Scripts\python.exe scripts\generate_readme_diagrams.py --run-dir runs\grid_v1 --out-dir docs\diagrams
.\.venv\Scripts\python.exe scripts\generate_readme_gifs.py --checkpoint runs\grid_v1\best.pt --out-dir docs\artifacts
```

---

<div align="center">

**LipRead Artifacts & Benchmark Report** · Verified Diagram Suite + Observed Inference GIFs

*Print / PDF Ready: Open any `docs/diagrams/*.html` artifact or `http://localhost:8501` and press `Ctrl+P` for a clean light-paper print layout.*

[Back to Top](#lipread-evaluation-artifacts--model-report) · [Project Overview README](../README.md)

</div>
