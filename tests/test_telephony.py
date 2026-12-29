"""Telephony channel tests: band limit, codec round trip, and length."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from voiceshield_infer.telephony import (  # noqa: E402
    amr_encoder_available,
    apply_telephony,
    eval_telephony,
)


def _tone(freq: float, seconds: float = 1.0, sr: int = 16_000) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    return (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_eval_telephony_returns_16k_length() -> None:
    audio = _tone(440.0, 1.5)
    out = eval_telephony(audio, 16_000)
    assert out.dtype == np.float32
    assert abs(out.shape[0] - audio.shape[0]) <= 4


def test_telephony_attenuates_above_phone_band() -> None:
    speech_band = eval_telephony(_tone(1000.0), 16_000)
    high_band = eval_telephony(_tone(6000.0), 16_000)
    speech_rms = float(np.sqrt(np.mean(speech_band**2)))
    high_rms = float(np.sqrt(np.mean(high_band**2)))
    assert speech_rms > 0.05
    assert high_rms < speech_rms * 0.05


def test_mulaw_and_alaw_change_the_waveform() -> None:
    audio = _tone(700.0)
    clean = apply_telephony(audio, 16_000, codec="none")
    mulaw = apply_telephony(audio, 16_000, codec="mulaw")
    alaw = apply_telephony(audio, 16_000, codec="alaw")
    assert float(np.max(np.abs(clean - mulaw))) > 1e-4
    assert float(np.max(np.abs(clean - alaw))) > 1e-4


def test_amrnb_roundtrip_when_encoder_is_built() -> None:
    if not amr_encoder_available():
        import pytest

        pytest.skip("AMR-NB encoder is not built; see benchmarks/README.md")
    audio = _tone(500.0)
    out = apply_telephony(audio, 16_000, codec="amrnb")
    assert out.shape[0] > 1000
    assert float(np.sqrt(np.mean(out**2))) > 0.01
