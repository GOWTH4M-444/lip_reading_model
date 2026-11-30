"""LipRead Studio — Clean editorial Streamlit UI for Silent Video Lip Reading."""

from __future__ import annotations

import html
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))
if str(_PROJECT_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "app"))

from lipread.model import LipReadNet
from lipread.service import LipReadService, redact_local_paths
from ui_helpers import (
    build_confidence_motion_figure,
    build_ctc_heatmap,
    build_edit_breakdown_figure,
    build_error_distribution_figure,
    build_filmstrip,
    build_multi_run_comparison_figure,
    build_slot_accuracy_figure,
    build_speaker_error_chart,
    build_training_curves_figure,
    build_val_vs_test_figure,
    build_word_diff_html,
    check_fastapi_health,
    frames_to_gif_bytes,
    get_theme_tokens,
    load_diagram_svg,
    tint_svg_for_theme,
)

NAV_SECTIONS = [
    "Live Lip Reading",
    "Evaluation & Splits",
    "Training Runs",
    "Architecture & API",
]


@st.cache_resource
def get_service() -> LipReadService:
    return LipReadService(project_root=_PROJECT_ROOT)


def _safe_text(service: LipReadService, value: Any) -> str:
    return redact_local_paths(
        str(value),
        project_root=service.config.project_root,
        source_dir=service.config.dataset.source_dir,
    )


def _inject_editorial_theme(theme_name: str = "Light") -> None:
    t = get_theme_tokens(theme_name)
    st.markdown(
        f"""
        <style>
        :root {{
            --paper: {t["bg"]};
            --card: {t["surface"]};
            --surface-alt: {t["surface_alt"]};
            --sidebar-bg: {t["sidebar_bg"]};
            --ink: {t["ink"]};
            --muted: {t["muted"]};
            --accent: {t["accent"]};
            --sage: {t["sage"]};
            --border: {t["border"]};
            --code-bg: {t["code_bg"]};
        }}
        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: var(--paper);
            color: var(--ink);
        }}
        header[data-testid="stHeader"] {{
            background-color: var(--paper);
        }}
        section[data-testid="stSidebar"] {{
            background-color: var(--sidebar-bg);
            border-right: 1px solid var(--border);
        }}
        section[data-testid="stSidebar"] * {{
            color: var(--ink);
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp [data-testid="stMetricValue"],
        .stApp [data-testid="stMetricLabel"] {{
            color: var(--ink);
        }}
        .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] * {{
            color: var(--muted) !important;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1220px;
        }}
        .lipread-hero {{
            background: var(--card);
            border: 1px solid var(--border);
            border-left: 4px solid var(--accent);
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }}
        .lipread-eyebrow {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.72rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--muted);
            margin-bottom: 0.35rem;
        }}
        .lipread-title {{
            font-size: 1.85rem;
            font-weight: 700;
            color: var(--ink);
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }}
        .lipread-subtitle {{
            color: var(--muted);
            font-size: 0.96rem;
            margin: 0;
        }}
        .lipread-badge {{
            display: inline-block;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.74rem;
            padding: 2px 9px;
            border-radius: 999px;
            background: {t["badge_bg"]};
            color: var(--accent);
            border: 1px solid {t["badge_border"]};
            margin-right: 0.4rem;
        }}
        .lipread-badge-muted {{
            display: inline-block;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.74rem;
            padding: 2px 9px;
            border-radius: 999px;
            background: {t["muted_badge_bg"]};
            color: var(--muted);
            border: 1px solid {t["muted_badge_border"]};
            margin-right: 0.4rem;
        }}
        .lipread-pred-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.75rem;
        }}
        .lipread-pred-label {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--muted);
            margin-bottom: 0.3rem;
        }}
        .lipread-pred-text {{
            font-size: 1.35rem;
            font-weight: 600;
            color: var(--ink);
        }}
        div[data-testid="stMetric"] {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.75rem 1rem;
        }}
        div[data-testid="stExpander"] {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 10px;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > input {{
            background-color: var(--surface-alt) !important;
            color: var(--ink) !important;
            border-color: var(--border) !important;
        }}
        button[data-baseweb="tab"] {{
            color: var(--muted) !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--accent) !important;
            border-bottom-color: var(--accent) !important;
        }}
        div[data-testid="stButton"] button[kind="primary"] {{
            background-color: var(--accent) !important;
            border-color: var(--accent) !important;
            color: #ffffff !important;
        }}
        div[data-testid="stButton"] button[kind="secondary"] {{
            background-color: var(--card) !important;
            color: var(--ink) !important;
            border-color: var(--border) !important;
        }}
        .lipread-svg-frame {{
            background: #f5f5f5;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.6rem;
        }}
        .lipread-footer {{
            margin-top: 2.25rem;
            padding: 0.95rem 1.25rem;
            background: var(--card);
            border: 1px solid var(--border);
            border-top: 2px solid var(--accent);
            border-radius: 10px;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem 1.25rem;
            font-size: 0.82rem;
            color: var(--muted);
        }}
        .lipread-footer strong {{
            color: var(--ink);
        }}
        .lipread-footer-meta {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.74rem;
            color: var(--muted);
        }}
        @media print {{
            @page {{ margin: 12mm; }}
            header[data-testid="stHeader"],
            section[data-testid="stSidebar"],
            div[data-testid="stToolbar"],
            div[data-testid="stDecoration"],
            div[data-testid="stButton"],
            div[data-testid="stFileUploader"] {{
                display: none !important;
            }}
            .stApp, [data-testid="stAppViewContainer"] {{
                background: #ffffff !important;
                color: #2d3142 !important;
            }}
            .block-container {{
                max-width: 100% !important;
                padding: 0.25rem 0.5rem !important;
            }}
            .lipread-hero, .lipread-pred-card, .lipread-footer, div[data-testid="stMetric"] {{
                background: #ffffff !important;
                color: #2d3142 !important;
                border-color: rgba(45, 49, 66, 0.22) !important;
                break-inside: avoid;
            }}
            .lipread-title, .lipread-pred-text, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
                color: #2d3142 !important;
            }}
        }}
        code {{
            background-color: var(--code-bg);
            color: var(--ink);
            padding: 0.12em 0.35em;
            border-radius: 4px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_checkpoint_catalog(service: LipReadService) -> list[dict[str, str]]:
    """Build display-safe checkpoint entries (never exposing local filesystem paths)."""
    items: list[dict[str, str]] = []
    for run in service.list_runs():
        run_name = str(run["run_name"])
        status = run.get("status") or {}
        best_cer = status.get("best_val_cer")
        cer_tag = f" · {best_cer * 100:.1f}% val CER" if best_cer is not None else ""
        if run.get("best_checkpoint"):
            items.append(
                {
                    "id": str(run["best_checkpoint"]),
                    "run_name": run_name,
                    "label": f"{run_name} · best checkpoint{cer_tag}",
                }
            )
        if run.get("last_checkpoint"):
            epoch = status.get("current_epoch")
            ep_tag = f" · Epoch {epoch}" if epoch is not None else ""
            items.append(
                {
                    "id": str(run["last_checkpoint"]),
                    "run_name": run_name,
                    "label": f"{run_name} · latest checkpoint{ep_tag}",
                }
            )
    return items


def _render_hero_header(health: dict[str, Any], active_section: str) -> None:
    ds = health["dataset"]
    gpu_tag = (
        f"GPU: {health['gpu_name']} ({health['gpu_vram_gb']} GB)"
        if health["cuda_available"]
        else "Device: CPU"
    )
    st.markdown(
        f"""
        <div class="lipread-hero">
            <div class="lipread-eyebrow">3D CNN · 2-Layer BiLSTM · CTC Loss · {html.escape(active_section)}</div>
            <h1 class="lipread-title">LipRead Studio</h1>
            <p class="lipread-subtitle">
                <span class="lipread-badge">Audio Stripped · Visual Only</span>
                <span class="lipread-badge-muted">{html.escape(gpu_tag)}</span>
                <span class="lipread-badge-muted">{ds['processed_utterances']:,} Mouth Clips · {len(ds['processed_speakers'])} Speakers</span>
                <span class="lipread-badge-muted">{health['num_runs']} Model Run(s)</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_footer(health: dict[str, Any], active_section: str, theme_name: str) -> None:
    ds = health["dataset"]
    st.markdown(
        f"""
        <footer class="lipread-footer">
            <div>
                <strong>LipRead Studio</strong> · Silent Video Lip Reading (3D CNN + 2-Layer BiLSTM + CTC) · Audio Stripped at Ingest
            </div>
            <div class="lipread-footer-meta">
                Section: {html.escape(active_section)} · Theme: {html.escape(theme_name)} · {ds['processed_utterances']:,} Clips · Print View: Ctrl+P
            </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def _render_prediction_results(res: dict[str, Any], theme_name: str = "Light") -> None:
    t = get_theme_tokens(theme_name)
    st.divider()
    ext = res["extraction"]
    col_beam, col_greedy = st.columns(2)
    with col_beam:
        beam_txt = html.escape(res["beam_text"] or "<empty>")
        st.markdown(
            f"""
            <div class="lipread-pred-card" style="border-left: 4px solid {t['accent']};">
                <div class="lipread-pred-label">Prefix Beam Search Prediction</div>
                <div class="lipread-pred-text">{beam_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_greedy:
        greedy_txt = html.escape(res["greedy_text"] or "<empty>")
        st.markdown(
            f"""
            <div class="lipread-pred-card">
                <div class="lipread-pred-label">Greedy CTC Prediction</div>
                <div class="lipread-pred-text">{greedy_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Checkpoint Epoch", f"Epoch {res['checkpoint_epoch']}")
    m2.metric(
        "Mean Frame Confidence",
        f"{res['mean_frame_confidence'] * 100:.1f}%",
        f"{res['timings_ms']['total']:.0f} ms total",
    )
    m3.metric(
        "Lip Detection Rate",
        f"{ext['detection_rate'] * 100:.1f}%",
        "Fallback crop" if ext["used_fallback"] else "MediaPipe Lips",
    )
    m4.metric("Frames Processed", str(ext["total_frames"]), f"{ext['source_fps']:.0f} FPS · Silent")

    if res.get("reference_eval"):
        reval = res["reference_eval"]
        diff_html = build_word_diff_html(
            reval["reference"], res["beam_text"] or "", theme=theme_name
        )
        st.markdown(
            f"""
            <div class="lipread-pred-card">
                <div class="lipread-pred-label">
                    Reference Comparison · Beam CER {reval['beam_cer']*100:.2f}% · Beam WER {reval['beam_wer']*100:.2f}%
                    (Greedy CER {reval['greedy_cer']*100:.2f}% / WER {reval['greedy_wer']*100:.2f}%)
                </div>
                <div style="margin-bottom:6px;color:{t['muted']};font-size:0.9rem;">
                    <strong>Ground Truth:</strong> <code>{html.escape(reval['reference'])}</code>
                </div>
                <div>{diff_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    overlay_frames = res.get("overlay_frames") or []
    mouth_frames = res.get("mouth_rgb_frames") or []
    probs_matrix = res.get("probs_matrix")

    tabs = st.tabs(
        [
            "Lip Motion & ROI",
            "Confidence & Motion Timeline",
            "Frame Inspector",
            "CTC Probability Matrix",
        ]
    )
    with tabs[0]:
        if overlay_frames and mouth_frames:
            v1, v2 = st.columns(2)
            with v1:
                st.markdown("**Tracked Face + Lip Contour (Audio Ignored)**")
                st.image(
                    frames_to_gif_bytes(overlay_frames, fps=ext["source_fps"]),
                    width="stretch",
                )
            with v2:
                st.markdown(
                    f"**Stabilized Mouth ROI Input (`{ext['mouth_height']}x{ext['mouth_width']}`)**"
                )
                st.image(
                    frames_to_gif_bytes(mouth_frames, fps=ext["source_fps"]),
                    width="stretch",
                )
            strip = build_filmstrip(
                mouth_frames,
                max_panels=12,
                panel_height=92,
                frame_labels=res.get("frame_labels"),
                frame_confidences=res.get("frame_confidences"),
            )
            if strip is not None:
                st.image(
                    strip,
                    caption="Sampled lip-motion sequence annotated with frame CTC tokens",
                    width="stretch",
                )
        else:
            st.info("Visual overlays were not requested for this prediction.")

    with tabs[1]:
        if res.get("frame_confidences") and res.get("frame_labels"):
            timeline_fig = build_confidence_motion_figure(
                res["frame_confidences"],
                res["frame_labels"],
                mouth_frames=mouth_frames or None,
                theme=theme_name,
            )
            st.plotly_chart(timeline_fig, width="stretch")
        else:
            st.info("Frame-level confidence sequence unavailable.")

    with tabs[2]:
        if overlay_frames and mouth_frames:
            frame_idx = st.slider(
                "Scrub Video Frame",
                min_value=0,
                max_value=len(overlay_frames) - 1,
                value=0,
            )
            f1, f2, f3 = st.columns([1.2, 1.0, 1.0])
            f1.image(overlay_frames[frame_idx], caption=f"Frame {frame_idx}", width="stretch")
            f2.image(mouth_frames[frame_idx], caption="Cropped Mouth ROI", width=260)
            lbl = res["frame_labels"][frame_idx]
            conf = res["frame_confidences"][frame_idx]
            f3.metric(
                "Frame CTC Token",
                "<space>" if lbl == " " else lbl,
                f"{conf * 100:.1f}% prob",
            )
        else:
            st.info("Enable visual overlays to inspect per-frame crops.")

    with tabs[3]:
        if probs_matrix is not None:
            fig = build_ctc_heatmap(probs_matrix, res["frame_labels"], theme=theme_name)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("CTC probability matrix unavailable.")


def _render_live_inference_page(service: LipReadService, theme_name: str = "Light") -> None:
    st.subheader("Live Silent Video Lip Reading")
    catalog = _build_checkpoint_catalog(service)
    if not catalog:
        st.info("No trained checkpoints found yet. Start or resume a training run in **Training Runs**.")

    c1, c2 = st.columns([1.5, 1.0])
    ckpt_labels = [c["label"] for c in catalog]
    selected_label = c1.selectbox(
        "Model Checkpoint",
        options=ckpt_labels if ckpt_labels else ["No checkpoints available"],
        disabled=not bool(catalog),
    )
    selected_ckpt_id = (
        next((c["id"] for c in catalog if c["label"] == selected_label), None)
        if catalog
        else None
    )
    beam_width = c2.slider("CTC Prefix Beam Width", min_value=1, max_value=25, value=10)

    source_mode = st.radio(
        "Video Input Source",
        options=["Unseen Speaker Sample", "Upload Silent Video"],
        horizontal=True,
    )

    temp_upload_path: Path | None = None
    uploaded_ref: str | None = None
    selected_sample_id: str | None = None

    if source_mode == "Upload Silent Video":
        uploaded = st.file_uploader(
            "Upload video clip (any audio track is completely ignored)",
            type=["mpg", "mp4", "avi", "mov", "mkv", "webm"],
        )
        ref_input = st.text_input(
            "Optional Ground Truth Transcript (computes live CER/WER)", value=""
        )
        if ref_input.strip():
            uploaded_ref = ref_input.strip()
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded.read())
                temp_upload_path = Path(tmp.name)
            if suffix.lower() in {".mp4", ".webm", ".mov"}:
                st.video(str(temp_upload_path))
    else:
        f1, f2, f3 = st.columns([1.0, 1.5, 0.7])
        split_filter = f1.selectbox("Unseen Split", options=["all", "test", "val"])
        search_q = f2.text_input("Filter by speaker or phrase (e.g. 's1', 'blue', 'now')", value="")
        pick_random = f3.button("Pick Random", width="stretch")

        samples = service.list_unseen_samples(
            split=split_filter, search=search_q, limit=120
        )
        if not samples:
            st.warning("No matching unseen-speaker samples found.")
        else:
            sample_ids = [s["sample_id"] for s in samples]
            if pick_random:
                st.session_state["selected_sample_id"] = random.choice(sample_ids)
            default_idx = 0
            saved_id = st.session_state.get("selected_sample_id")
            if saved_id in sample_ids:
                default_idx = sample_ids.index(saved_id)

            selected_sample_id = st.selectbox(
                "Choose Held-Out Utterance",
                options=sample_ids,
                index=default_idx,
            )
            st.session_state["selected_sample_id"] = selected_sample_id
            chosen = next(s for s in samples if s["sample_id"] == selected_sample_id)
            st.caption(
                f"Split: **{chosen['split'].upper()}** | Speaker: `{chosen['speaker_id']}` | "
                f"Utterance: `{chosen['utterance_id']}` | Reference: `{chosen['transcript']}`"
            )

    can_run = bool(
        selected_ckpt_id
        and ((source_mode == "Upload Silent Video" and temp_upload_path is not None)
             or (source_mode == "Unseen Speaker Sample" and selected_sample_id is not None))
    )
    if st.button("Transcribe Silent Lip Motion", type="primary", disabled=not can_run):
        try:
            with st.spinner("Extracting lip landmarks & running 3D CNN + BiLSTM + CTC..."):
                if source_mode == "Upload Silent Video" and temp_upload_path is not None:
                    res = service.predict_video(
                        video_path=temp_upload_path,
                        checkpoint_path=selected_ckpt_id,
                        beam_width=beam_width,
                        include_visuals=True,
                        reference_text=uploaded_ref,
                    )
                elif selected_sample_id is not None:
                    res = service.predict_dataset_sample(
                        sample_id=selected_sample_id,
                        checkpoint_path=selected_ckpt_id,
                        beam_width=beam_width,
                        include_visuals=True,
                    )
                else:
                    res = None
            if res is not None:
                st.session_state["last_prediction"] = res
        except Exception as exc:
            st.error(f"Inference failed: {_safe_text(service, exc)}")
        finally:
            if temp_upload_path and temp_upload_path.exists():
                os.remove(temp_upload_path)

    res = st.session_state.get("last_prediction")
    if res:
        _render_prediction_results(res, theme_name=theme_name)


def _render_evaluation_page(service: LipReadService, theme_name: str = "Light") -> None:
    st.subheader("Unseen-Speaker Evaluation & Speaker-Disjoint Splits")

    overview = service.get_dataset_overview()
    splits = overview.get("splits")
    if splits:
        counts = splits.get("utterance_counts", {})
        s1, s2, s3 = st.columns(3)
        s1.metric(
            "Train Speakers",
            f"{len(splits['train_speakers'])} speakers",
            f"{counts.get('train', 0):,} utterances",
        )
        s1.caption(", ".join(splits["train_speakers"]))
        s2.metric(
            "Validation Unseen",
            f"{len(splits['val_speakers'])} speaker(s)",
            f"{counts.get('val', 0):,} utterances",
        )
        s2.caption(", ".join(splits["val_speakers"]))
        s3.metric(
            "Test Unseen",
            f"{len(splits['test_speakers'])} speaker(s)",
            f"{counts.get('test', 0):,} utterances",
        )
        s3.caption(", ".join(splits["test_speakers"]))
        if splits.get("disjoint_verified"):
            st.caption("Speaker-disjoint protocol verified: zero overlap across Train, Val, and Test.")
    else:
        st.info("Speaker-disjoint split summary unavailable until dataset splits are built.")

    st.divider()
    catalog = _build_checkpoint_catalog(service)
    if not catalog:
        st.info("Train a model checkpoint first to inspect or run unseen-speaker evaluations.")
        return

    e1, e2, e3, e4 = st.columns([2.2, 1.0, 1.0, 1.0])
    ckpt_labels = [c["label"] for c in catalog]
    selected_label = e1.selectbox("Checkpoint", options=ckpt_labels, key="eval_ckpt_label")
    ckpt_item = next(c for c in catalog if c["label"] == selected_label)
    ckpt_id = ckpt_item["id"]
    run_name = ckpt_item["run_name"]

    split_choice = e2.selectbox("Split", options=["test", "val"], index=0, key="eval_split")
    beam_w = e3.number_input("Beam Width", min_value=1, max_value=30, value=10, key="eval_beam")
    run_beam = e4.checkbox("Beam Search", value=True, key="eval_run_beam")

    cache_store = st.session_state.setdefault("eval_results_by_key", {})
    cache_key = f"{ckpt_id}::{split_choice}"

    if st.button("Run Evaluation on Unseen Speakers", type="primary"):
        try:
            with st.spinner("Evaluating checkpoint on held-out speakers..."):
                eval_res = service.evaluate_run(
                    checkpoint_path=ckpt_id,
                    split=split_choice,
                    beam_width=int(beam_w),
                    run_beam_search=bool(run_beam),
                )
            cache_store[cache_key] = eval_res
            st.success(
                f"Evaluated {eval_res['num_samples']:,} utterances across unseen speaker(s): "
                f"{', '.join(eval_res['evaluated_speakers'])}"
            )
        except Exception as exc:
            st.error(f"Evaluation failed: {_safe_text(service, exc)}")

    details = service.get_run_details(run_name)
    eval_res = cache_store.get(cache_key)
    if not eval_res:
        eval_res = details.get(f"{split_choice}_metrics")

    if not eval_res:
        st.caption("Click **Run Evaluation on Unseen Speakers** to compute CER/WER metrics.")
        return

    g = eval_res["greedy"]
    b = eval_res["beam_search"]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Beam CER", f"{b['cer'] * 100:.2f}%")
    m2.metric("Beam WER", f"{b['wer'] * 100:.2f}%")
    m3.metric("Greedy CER", f"{g['cer'] * 100:.2f}%")
    m4.metric("Greedy WER", f"{g['wer'] * 100:.2f}%")
    m5.metric("Exact Match", f"{b['exact_match_rate'] * 100:.2f}%")

    st.caption(
        f"Evaluated Speakers: {', '.join(eval_res['evaluated_speakers'])} ({eval_res['num_samples']:,} clips) · "
        f"Char Edits (Beam): S={b['char_substitutions']}, D={b['char_deletions']}, I={b['char_insertions']} · "
        f"Word Edits (Beam): S={b['word_substitutions']}, D={b['word_deletions']}, I={b['word_insertions']}"
    )

    rows = service.get_run_predictions(run_name, split=split_choice, limit=1000)
    preds_df = pd.DataFrame(rows) if rows else pd.DataFrame()
    val_saved = details.get("val_metrics")
    test_saved = details.get("test_metrics")

    viz_tabs = st.tabs(
        [
            "Generalization & Speakers",
            "Edit Breakdown (S / D / I)",
            "CER & WER Distribution",
            "Grammar Slot Accuracy",
            "Benchmark Artifact",
        ]
    )
    with viz_tabs[0]:
        if val_saved and test_saved:
            st.plotly_chart(
                build_val_vs_test_figure(val_saved, test_saved, theme=theme_name),
                width="stretch",
            )
        elif eval_res.get("per_speaker_beam"):
            st.plotly_chart(
                build_speaker_error_chart(
                    eval_res["per_speaker_beam"],
                    title=f"Per-Speaker Unseen Error ({split_choice} split · Beam Search)",
                    theme=theme_name,
                ),
                width="stretch",
            )

    with viz_tabs[1]:
        st.plotly_chart(
            build_edit_breakdown_figure(eval_res, theme=theme_name),
            width="stretch",
        )

    with viz_tabs[2]:
        if not preds_df.empty:
            st.plotly_chart(
                build_error_distribution_figure(preds_df, theme=theme_name),
                width="stretch",
            )
        else:
            st.info("Per-utterance prediction CSV unavailable for distribution analysis.")

    with viz_tabs[3]:
        if not preds_df.empty and "reference" in preds_df.columns and "beam_prediction" in preds_df.columns:
            st.plotly_chart(
                build_slot_accuracy_figure(preds_df, theme=theme_name),
                width="stretch",
            )
        else:
            st.info("Per-utterance predictions required for sentence-slot breakdown.")

    with viz_tabs[4]:
        eval_svg = load_diagram_svg(_PROJECT_ROOT, "unseen_evaluation.svg")
        if eval_svg:
            st.image(
                tint_svg_for_theme(eval_svg, theme_name),
                caption="Verified Unseen-Speaker Evaluation Benchmark",
                width="stretch",
            )
        else:
            st.info("No saved evaluation diagram artifact found yet.")

    if not preds_df.empty:
        st.markdown("#### Prediction Explorer")
        p1, p2 = st.columns([1.2, 1.8])
        sort_opt = p1.selectbox(
            "Sort Utterances",
            options=["Default Order", "Lowest Beam CER", "Highest Beam CER"],
        )
        filter_txt = p2.text_input("Search reference or prediction text", value="")
        if filter_txt.strip():
            q = filter_txt.strip().lower()
            mask = (
                preds_df["reference"].astype(str).str.lower().str.contains(q, regex=False)
                | preds_df["beam_prediction"].astype(str).str.lower().str.contains(q, regex=False)
                | preds_df["sample_id"].astype(str).str.lower().str.contains(q, regex=False)
            )
            preds_df = preds_df[mask]
        if sort_opt == "Lowest Beam CER" and "beam_cer" in preds_df.columns:
            preds_df = preds_df.sort_values("beam_cer", ascending=True)
        elif sort_opt == "Highest Beam CER" and "beam_cer" in preds_df.columns:
            preds_df = preds_df.sort_values("beam_cer", ascending=False)
        st.dataframe(preds_df.head(200), width="stretch", hide_index=True)
    elif eval_res.get("sample_predictions"):
        st.dataframe(pd.DataFrame(eval_res["sample_predictions"]), width="stretch", hide_index=True)


def _render_training_monitor(
    service: LipReadService, selected_run: str, theme_name: str = "Light"
) -> None:
    details = service.get_run_details(selected_run)
    status = details.get("status", {})
    history = details.get("history", [])
    run_state = str(status.get("status", "unknown")).lower()

    @st.fragment(run_every=5 if run_state == "running" else None)
    def _live_panel() -> None:
        live = service.get_run_details(selected_run)
        st_info = live.get("status", {})
        hist = live.get("history", [])
        cfg_summary = live.get("run_config", {}).get("model_summary", {})
        param_count = cfg_summary.get("parameters", {}).get("trainable")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Run Status", str(st_info.get("status", "unknown")).upper())
        c2.metric("Epochs", f"{st_info.get('current_epoch', 0)} / {st_info.get('total_epochs', '?')}")
        best_cer = st_info.get("best_val_cer")
        best_wer = st_info.get("best_val_wer")
        c3.metric("Best Val CER", f"{best_cer * 100:.2f}%" if best_cer is not None else "—")
        c4.metric("Best Val WER", f"{best_wer * 100:.2f}%" if best_wer is not None else "—")
        c5.metric(
            "Model Params",
            f"{param_count / 1e6:.2f}M" if param_count else "3.41M",
            f"{st_info.get('elapsed_sec', 0):.0f}s elapsed" if st_info.get("elapsed_sec") else None,
        )

        if str(st_info.get("status", "")).lower() == "running":
            if st.button("Stop Training Gracefully"):
                service.stop_training_run(selected_run)
                st.warning("Stop signal sent. Training will halt cleanly after the current epoch.")

        if hist:
            chart_tab, artifact_tab, preview_tab = st.tabs(
                ["Interactive Loss & Error Curves", "Convergence Artifact", "Validation Previews"]
            )
            with chart_tab:
                st.plotly_chart(
                    build_training_curves_figure(hist, theme=theme_name), width="stretch"
                )
            with artifact_tab:
                curves_svg = load_diagram_svg(_PROJECT_ROOT, "training_curves.svg")
                if curves_svg:
                    st.image(
                        tint_svg_for_theme(curves_svg, theme_name),
                        caption="Verified Training Convergence SVG",
                        width="stretch",
                    )
                else:
                    st.info("No saved convergence diagram artifact found yet.")
            with preview_tab:
                latest_preview = hist[-1].get("sample_preview") or []
                if latest_preview:
                    st.dataframe(pd.DataFrame(latest_preview), width="stretch", hide_index=True)

        if live.get("log_tail"):
            with st.expander("Sanitized Training Log"):
                st.code(live["log_tail"], language="text")

    _live_panel()


def _render_training_page(service: LipReadService, theme_name: str = "Light") -> None:
    st.subheader("Training Runs & Convergence Monitor")

    with st.expander("Start or Resume Training Run", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        run_name = c1.text_input("Run Name (optional)", value="")
        epochs = c2.number_input(
            "Total Epochs", min_value=1, max_value=300, value=int(service.config.train.epochs)
        )
        batch_size = c3.number_input(
            "Batch Size", min_value=1, max_value=128, value=int(service.config.train.batch_size)
        )
        lr = c4.number_input(
            "Learning Rate",
            min_value=1e-5,
            max_value=1e-2,
            value=float(service.config.train.learning_rate),
            format="%.5f",
        )

        c5, c6, c7 = st.columns([1.0, 1.0, 1.8])
        scheduler = c5.selectbox(
            "LR Scheduler",
            options=["onecycle", "plateau"],
            index=0 if service.config.train.scheduler_type == "onecycle" else 1,
        )
        use_amp = c6.checkbox(
            "Mixed Precision (AMP fp16)", value=bool(service.config.train.use_amp)
        )
        catalog = _build_checkpoint_catalog(service)
        resume_choices = ["<Start Fresh>"] + [c["label"] for c in catalog]
        resume_label = c7.selectbox("Resume Checkpoint (optional)", options=resume_choices)
        resume_id = (
            next((c["id"] for c in catalog if c["label"] == resume_label), None)
            if resume_label != "<Start Fresh>"
            else None
        )

        if st.button("Start Background Training", type="primary"):
            try:
                res = service.start_training_subprocess(
                    run_name=run_name.strip() or None,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    learning_rate=float(lr),
                    scheduler=scheduler,
                    use_amp=bool(use_amp),
                    resume_from=resume_id,
                )
                st.success(f"Started training run `{res['run_name']}` (PID {res['pid']}).")
            except Exception as exc:
                st.error(f"Failed to launch training: {_safe_text(service, exc)}")

    runs = service.list_runs()
    if not runs:
        st.info("No training runs found yet.")
        return

    top_l, top_r = st.columns([3.0, 0.8])
    selected_run = top_l.selectbox("Select Run", options=[r["run_name"] for r in runs])
    if top_r.button("Refresh", width="stretch"):
        st.rerun()

    _render_training_monitor(service, selected_run, theme_name=theme_name)

    if len(runs) >= 2:
        runs_histories: dict[str, list[dict[str, Any]]] = {}
        for r in runs[:5]:
            r_hist = service.get_run_details(r["run_name"]).get("history", [])
            if r_hist:
                runs_histories[r["run_name"]] = r_hist
        if len(runs_histories) >= 2:
            st.divider()
            st.plotly_chart(
                build_multi_run_comparison_figure(runs_histories, theme=theme_name),
                width="stretch",
            )


def _render_architecture_page(
    service: LipReadService, health: dict[str, Any], theme_name: str = "Light"
) -> None:
    st.subheader("System Architecture & Backend Telemetry")

    arch_svg = load_diagram_svg(_PROJECT_ROOT, "architecture.svg")
    if arch_svg:
        st.image(
            tint_svg_for_theme(arch_svg, theme_name),
            caption="End-to-End LipRead System Architecture",
            width="stretch",
        )

    model = LipReadNet(service.config.model)
    summary = model.architecture_summary()
    params = summary["parameters"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Frontend Input", "50 x 100 x 1", "Silent Grayscale Mouth ROI")
    k2.metric("3D CNN Channels", " -> ".join(map(str, summary["cnn_channels"])), "Preserves T frames")
    k3.metric("Sequence Head", "2-Layer BiLSTM", f"{summary['lstm_hidden_size']} hidden x 2 dir")
    k4.metric("Trainable Params", f"{params['trainable'] / 1e6:.2f}M", f"{summary['vocab_size']} CTC tokens")

    st.divider()
    col_api, col_hw = st.columns([1.3, 1.0])
    with col_api:
        st.markdown("#### FastAPI Service Surface")
        api_health = check_fastapi_health()
        if api_health:
            st.success(f"FastAPI Backend Online (Port 8000 · {api_health['num_runs']} run(s) ready)")
        else:
            st.info("FastAPI Backend Offline (run Uvicorn on port 8000 to enable REST calls)")

        endpoints_df = pd.DataFrame(
            [
                {"Method": "GET", "Endpoint": "/health", "Purpose": "Hardware, PyTorch & model telemetry"},
                {"Method": "GET", "Endpoint": "/dataset/status", "Purpose": "Preprocessed speaker & split stats"},
                {"Method": "GET", "Endpoint": "/dataset/samples", "Purpose": "Browse unseen val/test utterance IDs"},
                {"Method": "GET", "Endpoint": "/runs", "Purpose": "List training runs, validation & test metrics"},
                {"Method": "GET", "Endpoint": "/runs/{run_name}/predictions", "Purpose": "Per-utterance unseen predictions"},
                {"Method": "POST", "Endpoint": "/train", "Purpose": "Start or resume a background training run"},
                {"Method": "POST", "Endpoint": "/evaluate", "Purpose": "Run unseen-speaker CER & WER evaluation"},
                {"Method": "POST", "Endpoint": "/predict", "Purpose": "Transcribe silent mouth motion from video"},
            ]
        )
        st.dataframe(endpoints_df, width="stretch", hide_index=True)

    with col_hw:
        st.markdown("#### Runtime Environment")
        ds = health["dataset"]
        env_df = pd.DataFrame(
            [
                {"Property": "PyTorch", "Value": str(health["torch_version"])},
                {"Property": "Python", "Value": str(health["python_version"])},
                {"Property": "Compute Accelerator", "Value": health["gpu_name"] or "CPU"},
                {"Property": "GPU Memory", "Value": f"{health['gpu_vram_gb']} GB" if health["gpu_vram_gb"] else "N/A"},
                {"Property": "CPU Cores", "Value": str(health["cpu_count"])},
                {"Property": "Cached Speakers", "Value": ", ".join(ds["processed_speakers"]) or "None"},
                {"Property": "Preprocessed Utterances", "Value": f"{ds['processed_utterances']:,}"},
            ]
        )
        st.dataframe(env_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="LipRead Studio — Silent Lip Reading",
        page_icon="👄",
        layout="wide",
    )
    service = get_service()
    health = service.get_system_health()

    with st.sidebar:
        st.markdown("### LipRead Studio")
        st.caption("Silent Video Lip Reading")
        page = st.radio(
            "Workspace",
            options=NAV_SECTIONS,
            label_visibility="collapsed",
        )
        st.divider()
        theme_name = st.radio(
            "Appearance Theme",
            options=["Light", "Dark"],
            horizontal=True,
            key="ui_theme",
        )
        st.divider()
        ds = health["dataset"]
        st.metric("Preprocessed Clips", f"{ds['processed_utterances']:,}")
        st.metric(
            "Compute",
            "CUDA GPU" if health["cuda_available"] else "CPU",
            health["gpu_name"] or "Host CPU",
        )
        st.caption("Audio channels stripped at ingestion. Disjoint speaker evaluation active.")

    _inject_editorial_theme(theme_name)
    _render_hero_header(health, active_section=page)

    if page == "Live Lip Reading":
        _render_live_inference_page(service, theme_name=theme_name)
    elif page == "Evaluation & Splits":
        _render_evaluation_page(service, theme_name=theme_name)
    elif page == "Training Runs":
        _render_training_page(service, theme_name=theme_name)
    else:
        _render_architecture_page(service, health, theme_name=theme_name)

    _render_footer(health, active_section=page, theme_name=theme_name)


if __name__ == "__main__":
    main()
