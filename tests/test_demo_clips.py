"""Shipped-model gates on the redistributable judge clips."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from voiceshield_infer.pipeline import analyze_pcm, default_model_path  # noqa: E402

SAMPLES = ROOT / "public" / "samples"

# Gates measured on models/voiceshield-dubai.fp16.onnx. The English generated
# clip is a documented miss and is asserted as ALLOW so a silent change fails.
EXPECTED = {
    "genuine-english.wav": "ALLOW",
    "genuine-arabic.wav": "ALLOW",
    "deepfake-english.wav": "ALLOW",
    "deepfake-english-mms.wav": "BLOCK & ESCALATE",
    "deepfake-arabic.wav": "BLOCK & ESCALATE",
    "genuine-arabic-telephony.wav": "STEP-UP CHALLENGE",
    "challenge-human.wav": "ALLOW",
    "challenge-clone.wav": "ALLOW",
}


@pytest.fixture(scope="module", autouse=True)
def require_model() -> None:
    try:
        default_model_path()
    except FileNotFoundError:
        pytest.skip("ONNX weights missing; run python3 scripts/install_model.py")


@pytest.mark.parametrize("name,gate", list(EXPECTED.items()))
def test_demo_clip_gate(name: str, gate: str) -> None:
    path = SAMPLES / name
    assert path.is_file()
    wav, sr = sf.read(path, dtype="float32")
    result = analyze_pcm(wav, sr)
    assert result["gate"] == gate
    assert result["model_id"] == "voiceshield-dubai-interp-a0.75"
