"""Inference smoke test on a redistributable demo clip."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from voiceshield_infer.pipeline import analyze_pcm, default_model_path  # noqa: E402

SAMPLE = ROOT / "public" / "samples" / "deepfake-arabic.wav"


def test_arabic_generated_clip_scores_as_spoof() -> None:
    try:
        default_model_path()
    except FileNotFoundError:
        pytest.skip("ONNX weights missing; run python3 scripts/install_model.py")
    wav, sr = sf.read(SAMPLE, dtype="float32")
    result = analyze_pcm(wav, sr)
    assert result["model_id"] == "voiceshield-dubai-interp-a0.75"
    assert result["spoof_probability"] >= 0.93
    assert result["gate"] == "BLOCK & ESCALATE"
    assert result["windows"]
