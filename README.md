<div align="center">

# LipRead — Silent Video Lip Reading

**`3D CNN` · `2-Layer BiLSTM` · `CTC Loss` · `Speaker-Disjoint Evaluation` · `Audio Ignored`**

[Animated Showcase](#animated-sample-inputs--observed-outputs-unseen-speakers) · [System Architecture](#system-architecture) · [Artifacts Index](#verified-diagram--evaluation-artifacts-index) · [Evaluation Results](#training--evaluation-results-runsgrid_v1) · [Quick Start](#quick-start) · [Detailed Docs](docs/README.md)

</div>

![LipRead Animatic Pipeline](docs/artifacts/hero_pipeline_animatic.gif)

End-to-end silent video lip-reading pipeline that takes **mouth frames with zero audio** and transcribes spoken text character-by-character using a **3D Convolutional Neural Network**, a **2-layer Bidirectional LSTM**, and **Connectionist Temporal Classification (CTC) loss**, evaluated strictly on **unseen speakers** via **Character Error Rate (CER)** and **Word Error Rate (WER)**.

> **Interactive Animatic Diagram:** [architecture_animatic.html](docs/diagrams/architecture_animatic.html) · **Full Evaluation Report:** [docs/README.md](docs/README.md) · **Verified Artifacts Manifest:** [artifacts_manifest.json](docs/artifacts/artifacts_manifest.json)

---

## Animated Sample Inputs & Observed Outputs (Unseen Speakers)

Every GIF below is generated directly by running the trained checkpoint (`runs/grid_v1/best.pt`, Epoch 4) via `scripts/generate_readme_gifs.py` on **held-out unseen speakers** (`test · s1` and `val · s15`) with zero audio input:

| Sample (`Split · Speaker`) | Silent Video Input (Tracked Lip ROI) | Observed Model Output (`best.pt` · Beam `w=10`) | Ground Truth vs Observed |
|---|---|---|---|
| **`s1/lbak1s`** (`Test · s1`) | ![s1/lbak1s input](docs/artifacts/s1_lbak1s_input.gif) | ![s1/lbak1s output](docs/artifacts/s1_lbak1s_output.gif) | **Ref:** `lay blue at k one soon`<br>**Pred:** `lay wree at k te soon`<br>**Beam CER:** `22.73%` · **WER:** `33.33%` |
| **`s1/lrar1s`** (`Test · s1`) | ![s1/lrar1s input](docs/artifacts/s1_lrar1s_input.gif) | ![s1/lrar1s output](docs/artifacts/s1_lrar1s_output.gif) | **Ref:** `lay red at r one soon`<br>**Pred:** `lay wree at k te soon`<br>**Beam CER:** `23.81%` · **WER:** `50.00%` |
| **`s15/lgak5s`** (`Val · s15`) | ![s15/lgak5s input](docs/artifacts/s15_lgak5s_input.gif) | ![s15/lgak5s output](docs/artifacts/s15_lgak5s_output.gif) | **Ref:** `lay green at k five soon`<br>**Pred:** `lay wree at k te soon`<br>**Beam CER:** `20.83%` · **WER:** `33.33%` |
| **`s1/bbaf2n`** (`Test · s1` · Error Case) | ![s1/bbaf2n input](docs/artifacts/s1_bbaf2n_input.gif) | ![s1/bbaf2n output](docs/artifacts/s1_bbaf2n_output.gif) | **Ref:** `bin blue at f two now`<br>**Pred:** `lay wree at k te soon`<br>**Beam CER:** `57.14%` · **WER:** `83.33%` |

---

## System Architecture

![LipRead Architecture](docs/diagrams/architecture.svg)

> Static Vector: [architecture.svg](docs/diagrams/architecture.svg) · Interactive HTML: [architecture.html](docs/diagrams/architecture.html) · Playable Step Trace: [architecture_animatic.html](docs/diagrams/architecture_animatic.html)

- **Mouth ROI Extraction (`src/lipread/mouth_extractor.py`)**: Reads video frames completely without audio, detects lip landmarks via MediaPipe `FaceLandmarker` (temporal EMA smoothing, optional lip-corner rotation alignment, strided interpolation, center fallback), and crops standardized `(T, H=50, W=100)` mouth frames.
- **Dataset & Speaker-Disjoint Splits (`src/lipread/dataset.py`)**: Extracts GRID video & `.align` transcripts, caches mouth-ROI `.npy` clips in parallel, and enforces strictly disjoint train / validation / test speaker splits.
- **Model (`src/lipread/model.py`)**: `3 x Conv3d` (`32 -> 64 -> 96`, preserves `T`) -> `AdaptiveAvgPool3d((T, 3, 6))` -> `256`-dim projection -> `2-Layer BiLSTM` (`256` hidden per direction) -> `Linear + log_softmax` over `28` CTC tokens (**3,410,428** trainable parameters).
- **Decoding & Metrics (`src/lipread/decoder.py`, `src/lipread/metrics.py`)**: Greedy CTC decoding + Prefix Beam Search (`beam_width=10`), Wagner-Fischer DP alignment tracebacks, exact CER/WER, edit composition (`S/D/I`), and 6-slot grammar accuracy.
- **LipRead Studio UI & Hardened REST API (`app/streamlit_app.py`, `src/lipread/api.py`, `src/lipread/service.py`)**:
  - **Streamlit Studio** (`:8501`): **Light & Dark themes**, 4 workspaces (**Live Lip Reading**, **Evaluation & Splits**, **Training Runs**, **Architecture & API**), DP-aligned token diff badges, synced lip-motion & frame-confidence timeline, token-annotated filmstrip, CTC probability heatmap, and host-path redaction.
  - **FastAPI Backend** (`:8000`): `runs/`-confined checkpoint validation, CORS middleware, 100 MB upload guard, cached MediaPipe inference, and REST endpoints (`/health`, `/dataset/status`, `/dataset/samples`, `/runs`, `/runs/{run_name}/predictions`, `/train`, `/evaluate`, `/predict`).

---

## Verified Diagram & Evaluation Artifacts Index

| Artifact | File | Interactive / Format | Description |
|---|---|---|---|
| Animated Hero Storyboard | [hero_pipeline_animatic.gif](docs/artifacts/hero_pipeline_animatic.gif) | Animated GIF | Live frame-by-frame silent lip-reading pipeline walkthrough |
| Sample Input & Output GIFs | [artifacts_manifest.json](docs/artifacts/artifacts_manifest.json) | 8 GIFs + Manifest | Real tracked lip inputs (`*_input.gif`) & CTC decoded outputs (`*_output.gif`) |
| Animated Execution Flow | [architecture_animatic.html](docs/diagrams/architecture_animatic.html) | Interactive HTML | Play/Pause/Step pipeline animation with reduced-motion fallback |
| System Architecture | [architecture.svg](docs/diagrams/architecture.svg) | SVG + [HTML](docs/diagrams/architecture.html) | Silent ingest -> MediaPipe ROI -> 3D CNN + BiLSTM + CTC -> UI & API |
| Training Convergence | [training_curves.svg](docs/diagrams/training_curves.svg) | SVG + [HTML](docs/diagrams/training_curves.html) | Epochs `1–10` unseen validation CER/WER with `BEST E4` marker |
| Unseen Evaluation | [unseen_evaluation.svg](docs/diagrams/unseen_evaluation.svg) | SVG + [HTML](docs/diagrams/unseen_evaluation.html) | Paired Validation (`s15`) vs Test (`s1`) Greedy & Beam (`w=10`) benchmark |
| Edit Breakdown | [edit_breakdown.svg](docs/diagrams/edit_breakdown.svg) | SVG + [HTML](docs/diagrams/edit_breakdown.html) | Character & word Substitution / Deletion / Insertion composition (`s1`) |
| Sentence Slot Accuracy | [slot_accuracy.svg](docs/diagrams/slot_accuracy.svg) | SVG + [HTML](docs/diagrams/slot_accuracy.html) | Exact word recognition accuracy across the 6 GRID sentence positions |

---

## Dataset & Speaker-Disjoint Splits

| Split | Speakers | Utterances | Overlap with Train |
|---|---|---:|---|
| Train | `s9`, `s10`, `s11`, `s12`, `s13` | 5,000 | — |
| Validation (Unseen) | `s15` | 1,000 | 0 speakers |
| Test (Unseen) | `s1` | 1,000 | 0 speakers |

---

## Training & Evaluation Results (`runs/grid_v1`)

Run [`grid_v1`](docs/artifacts/metrics/status.json) trained on GPU (`cuda`, AMP fp16, `batch_size=16`, OneCycleLR `max_lr=0.0008`) for **10 epochs**, selecting `runs/grid_v1/best.pt` at **Epoch 4** (`val_CER=56.15%`, `val_WER=86.80%`).

![Training Curves](docs/diagrams/training_curves.svg)

![Unseen-Speaker Evaluation](docs/diagrams/unseen_evaluation.svg)

| Split | Unseen Speaker(s) | Clips | Greedy CER | Beam CER (`w=10`) | Greedy WER | Beam WER (`w=10`) | Artifact |
|---|---|---:|---:|---:|---:|---:|---|
| Validation | `s15` | 1,000 | 56.15% | 56.14% | 86.80% | 86.80% | [val_metrics.json](docs/artifacts/metrics/val_metrics.json) |
| Test | `s1` | 1,000 | 56.18% | 56.18% | 86.85% | 86.85% | [test_metrics.json](docs/artifacts/metrics/test_metrics.json) |

![Edit Error Breakdown](docs/diagrams/edit_breakdown.svg)

![Sentence Slot Accuracy](docs/diagrams/slot_accuracy.svg)

---

## Saved Benchmark & Local Run Artifacts

Sanitized JSON benchmark logs are committed under `docs/artifacts/metrics/`, while binary checkpoints and large CSVs remain gitignored under `runs/grid_v1/`:

| File | Artifact Type | Description |
|---|---|---|
| [history.json](docs/artifacts/metrics/history.json) | Training Log JSON | Per-epoch train/val loss, CER, WER, LR, and prediction previews |
| [status.json](docs/artifacts/metrics/status.json) | Run Telemetry JSON | Completion status, elapsed time, and best validation metrics |
| [test_metrics.json](docs/artifacts/metrics/test_metrics.json) | Evaluation JSON | Unseen test speaker (`s1`, 1,000 clips) greedy & beam CER/WER + edit counts |
| [val_metrics.json](docs/artifacts/metrics/val_metrics.json) | Evaluation JSON | Unseen validation speaker (`s15`, 1,000 clips) greedy & beam metrics |
| `runs/grid_v1/best.pt` | Model Checkpoint *(local)* | Best validation CER checkpoint (Epoch 4, gitignored) |
| `runs/grid_v1/last.pt` | Model Checkpoint *(local)* | Final Epoch 10 state for resuming training (gitignored) |
| `runs/grid_v1/*_predictions.csv` | Predictions CSV *(local)* | Full 1,000-row per-utterance predictions on `s1` & `s15` (gitignored) |

> **Baseline Note:** Training was capped at 10 epochs as a lightweight baseline; resume toward lower CER/WER with `--resume-from runs\grid_v1\last.pt --epochs 25`.

---

## Quick Start

```powershell
# 1. Run test suite
.\.venv\Scripts\python.exe -m pytest -v

# 2. Extract dataset, build speaker-disjoint splits, and preprocess mouth ROIs
.\.venv\Scripts\python.exe scripts\prepare_data.py --extract --build-splits --preprocess --workers 6 --landmark-stride 5

# 3. Train 3D CNN + 2-Layer BiLSTM + CTC model
.\.venv\Scripts\python.exe scripts\train.py --run-name grid_v1 --epochs 10 --batch-size 16 --lr 0.0008 --scheduler onecycle --device cuda

# 4. Evaluate strictly on unseen test speakers (CER & WER)
.\.venv\Scripts\python.exe scripts\evaluate.py --checkpoint runs\grid_v1\best.pt --split test --beam-width 10

# 5. Regenerate verified diagrams and animated sample GIF artifacts
.\.venv\Scripts\python.exe scripts\generate_readme_diagrams.py --run-dir runs\grid_v1 --out-dir docs\diagrams
.\.venv\Scripts\python.exe scripts\generate_readme_gifs.py --checkpoint runs\grid_v1\best.pt --out-dir docs\artifacts

# 6. Launch Streamlit Studio (:8501) and FastAPI Backend (:8000)
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py --server.port 8501
.\.venv\Scripts\python.exe -m uvicorn lipread.api:app --host 127.0.0.1 --port 8000
```

---

<div align="center">

**LipRead Studio** · Silent Video Lip Reading Pipeline (`3D CNN + 2-Layer BiLSTM + CTC`)

Unseen-Speaker Benchmark: `Val s15 Beam CER 56.14%` · `Test s1 Beam CER 56.18%` · `3,410,428 Trainable Parameters`

*Print / PDF Export: All interactive diagrams ([docs/diagrams/](docs/diagrams/architecture.html)) and the Streamlit Studio (`Ctrl+P`) include `@media print` stylesheets for clean printable reports.*

[Back to Top](#lipread--silent-video-lip-reading) · [Full Evaluation & Model Card](docs/README.md) · [Artifacts Manifest](docs/artifacts/artifacts_manifest.json)

</div>
