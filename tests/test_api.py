"""API test against a real PCM WAV file and the loaded ONNX model."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT))

from server.app import app  # noqa: E402
from voiceshield_infer.pipeline import default_model_path  # noqa: E402

SAMPLE = ROOT / "public" / "samples" / "vocoder-clone.wav"


@pytest.fixture(scope="module")
def client() -> TestClient:
    try:
        default_model_path()
    except FileNotFoundError:
        pytest.skip("ONNX weights missing; run python3 scripts/fetch_model.py")
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_model(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["model_id"] == "Tamarillo/voice-deepfake-guard-small-en"


def test_analyze_real_wav(client: TestClient) -> None:
    assert SAMPLE.is_file()
    with SAMPLE.open("rb") as handle:
        response = client.post("/api/v1/analyze", files={"file": ("vocoder-clone.wav", handle, "audio/wav")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_id"] == "Tamarillo/voice-deepfake-guard-small-en"
    assert 0.0 <= body["spoof_probability"] <= 1.0
    assert 0 <= body["risk_score"] <= 100
    assert body["gate"] in {"ALLOW", "STEP-UP CHALLENGE", "BLOCK & ESCALATE"}
    assert body["windows"]
    assert body["latency_ms"] > 0
    assert body["sample_rate"] == 16_000
    assert body["duration_sec"] > 1


def test_analyze_resampled_wav(client: TestClient) -> None:
    audio, sr = sf.read(SAMPLE, dtype="float32")
    assert sr == 16_000
    # Write a 48 kHz copy so the API path has to resample.
    ratio = 3
    up = np.repeat(audio, ratio).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, up, 48_000, format="WAV")
    buffer.seek(0)
    response = client.post("/api/v1/analyze", files={"file": ("tone-48k.wav", buffer, "audio/wav")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source_sample_rate"] == 48_000
    assert body["sample_rate"] == 16_000
    assert body["windows"]
