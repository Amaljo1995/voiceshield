"""FastAPI inference service for VoiceShield."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "server") not in sys.path:
    sys.path.insert(0, str(ROOT / "server"))

from voiceshield_infer.constants import MAX_UPLOAD_BYTES, MODEL_ID, MODEL_REVISION
from voiceshield_infer.pipeline import decode_audio_bytes, default_model_path, get_engine

app = FastAPI(title="VoiceShield inference", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.on_event("startup")
def load_model() -> None:
    get_engine()


@app.get("/api/v1/health")
def health() -> dict:
    engine = get_engine()
    return {
        "ok": True,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_path": str(engine.model_path),
        "runtime": "onnxruntime-cpu",
    }


@app.post("/api/v1/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="empty audio upload")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="audio upload exceeds 15 MB")
    try:
        samples, sample_rate = decode_audio_bytes(payload)
        return get_engine().analyze_pcm(samples, sample_rate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # decode failures from libsndfile
        raise HTTPException(status_code=400, detail=f"could not decode audio: {exc}") from exc


@app.get("/models/voice-deepfake-guard-small-en.fp16.onnx")
def model_file():
    return FileResponse(default_model_path(), media_type="application/octet-stream")


DIST = ROOT / "dist"
if DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        candidate = DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(DIST / "index.html")
