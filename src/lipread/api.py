"""FastAPI backend exposing dataset prep, training control, evaluation, and silent video inference."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from lipread.service import LipReadService, redact_local_paths

MAX_UPLOAD_BYTES = 100 * 1024 * 1024


class PrepareDatasetRequest(BaseModel):
    extract: bool = True
    build_splits: bool = True
    preprocess: bool = True
    speakers: list[str] | None = None
    limit: int | None = Field(default=None, ge=1)
    force: bool = False
    workers: int = Field(default=1, ge=1, le=16)
    landmark_stride: int = Field(default=1, ge=1, le=15)


class StartTrainRequest(BaseModel):
    run_name: str | None = None
    epochs: int | None = Field(default=None, ge=1, le=500)
    batch_size: int | None = Field(default=None, ge=1, le=128)
    learning_rate: float | None = Field(default=None, gt=0)
    scheduler: str | None = None
    use_amp: bool = True
    device: str | None = None
    resume_from: str | None = None


class EvaluateRequest(BaseModel):
    checkpoint_path: str
    split: str = "test"
    beam_width: int = Field(default=10, ge=1, le=50)
    run_beam_search: bool = True
    device: str | None = None


def create_app(service: LipReadService | None = None) -> FastAPI:
    svc = service or LipReadService()
    app = FastAPI(
        title="LipRead Silent Video Backend API",
        version="0.2.0",
        description="3D CNN + 2-Layer BiLSTM + CTC silent lip-reading REST backend",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _safe_err(exc: Exception) -> str:
        return redact_local_paths(
            str(exc), svc.config.project_root, svc.config.dataset.source_dir
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return svc.get_system_health()

    @app.get("/dataset/status")
    def dataset_status() -> dict[str, Any]:
        return svc.get_dataset_overview()

    @app.get("/dataset/samples")
    def dataset_samples(
        split: str = Query(default="all", pattern="^(all|val|test)$"),
        search: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> dict[str, Any]:
        return {"samples": svc.list_unseen_samples(split=split, search=search, limit=limit)}

    @app.post("/dataset/prepare")
    def dataset_prepare(req: PrepareDatasetRequest) -> dict[str, Any]:
        try:
            return svc.prepare_dataset(
                extract=req.extract,
                build_splits=req.build_splits,
                preprocess=req.preprocess,
                speakers=req.speakers,
                limit=req.limit,
                force=req.force,
                workers=req.workers,
                landmark_stride=req.landmark_stride,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_err(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_err(exc)) from exc

    @app.get("/runs")
    def list_runs() -> dict[str, Any]:
        return {"runs": svc.list_runs()}

    @app.get("/runs/{run_name}")
    def get_run(run_name: str) -> dict[str, Any]:
        try:
            return svc.get_run_details(run_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_err(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_err(exc)) from exc

    @app.get("/runs/{run_name}/predictions")
    def get_run_predictions(
        run_name: str,
        split: str = Query(default="test", pattern="^(test|val)$"),
        limit: int = Query(default=200, ge=1, le=2000),
    ) -> dict[str, Any]:
        try:
            rows = svc.get_run_predictions(run_name, split=split, limit=limit)
            return {"run_name": run_name, "split": split, "predictions": rows}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_err(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_err(exc)) from exc

    @app.post("/train", status_code=202)
    def start_train(req: StartTrainRequest) -> dict[str, Any]:
        try:
            return svc.start_training_subprocess(
                run_name=req.run_name,
                epochs=req.epochs,
                batch_size=req.batch_size,
                learning_rate=req.learning_rate,
                scheduler=req.scheduler,
                use_amp=req.use_amp,
                device_str=req.device,
                resume_from=req.resume_from,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_err(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_err(exc)) from exc

    @app.post("/runs/{run_name}/stop")
    def stop_train(run_name: str) -> dict[str, str]:
        try:
            return svc.stop_training_run(run_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_err(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_err(exc)) from exc

    @app.post("/evaluate")
    def evaluate(req: EvaluateRequest) -> dict[str, Any]:
        try:
            resolved_ckpt = svc.resolve_checkpoint_path(
                req.checkpoint_path, restrict_to_runs=True, must_exist=True
            )
            return svc.evaluate_run(
                checkpoint_path=resolved_ckpt,
                split=req.split,
                beam_width=req.beam_width,
                run_beam_search=req.run_beam_search,
                device_str=req.device,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_err(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_err(exc)) from exc

    @app.post("/predict")
    async def predict(
        video: UploadFile = File(...),
        checkpoint_path: str = Form(...),
        beam_width: int = Form(10),
        reference_text: str | None = Form(None),
        device: str | None = Form(None),
    ) -> dict[str, Any]:
        try:
            resolved_ckpt = svc.resolve_checkpoint_path(
                checkpoint_path, restrict_to_runs=True, must_exist=True
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=_safe_err(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_safe_err(exc)) from exc

        content = await video.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded video exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
            )

        suffix = Path(video.filename or "clip.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        try:
            return svc.predict_video(
                video_path=tmp_path,
                checkpoint_path=resolved_ckpt,
                beam_width=beam_width,
                device_str=device,
                include_visuals=False,
                reference_text=reference_text,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=_safe_err(exc)) from exc
        finally:
            if tmp_path.exists():
                os.remove(tmp_path)

    return app


app = create_app()
