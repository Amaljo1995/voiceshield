"""Precomputed demo verdicts must match the shipped model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from voiceshield_infer.constants import MODEL_SHA256  # noqa: E402
from voiceshield_infer.pipeline import analyze_pcm, default_model_path  # noqa: E402

VERDICTS = json.loads((ROOT / "public" / "demo-verdicts.json").read_text())
SAMPLES = ROOT / "public" / "samples"


@pytest.fixture(scope="module", autouse=True)
def require_model() -> None:
    try:
        default_model_path()
    except FileNotFoundError:
        pytest.skip("ONNX weights missing; run python3 scripts/install_model.py")


def test_precomputed_hash_matches_shipped_model() -> None:
    assert VERDICTS["model_sha256"] == MODEL_SHA256
    assert VERDICTS["model_sha256"].startswith("b12b5a94")
    assert "precomputed by the same model, hash b12b5a94" in VERDICTS["label"]


@pytest.mark.parametrize("name", sorted(VERDICTS["clips"]))
def test_precomputed_clip_matches_live_score(name: str) -> None:
    path = SAMPLES / name
    wav, sr = sf.read(path, dtype="float32")
    live = analyze_pcm(wav, sr)
    cached = VERDICTS["clips"][name]
    assert cached["gate"] == live["gate"]
    assert cached["risk_score"] == live["risk_score"]
    assert cached["spoof_probability"] == live["spoof_probability"]
