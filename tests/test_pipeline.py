"""Unit tests for resampling, windowing, and gate thresholds."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from voiceshield_infer.pipeline import (  # noqa: E402
    aggregate_probabilities,
    gate_for_probability,
    normalize_window,
    resample_mono,
    risk_from_probability,
    sliding_windows,
)


def test_resample_changes_length_to_16k() -> None:
    sr = 48_000
    seconds = 1.0
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    out = resample_mono(tone, sr, 16_000)
    assert out.dtype == np.float32
    assert abs(out.shape[0] - 16_000) <= 2
    # A 440 Hz tone should remain the dominant peak after resampling.
    spectrum = np.abs(np.fft.rfft(out * np.hanning(out.shape[0])))
    freqs = np.fft.rfftfreq(out.shape[0], 1 / 16_000)
    peak = float(freqs[int(np.argmax(spectrum[1:]) + 1)])
    assert abs(peak - 440) < 8


def test_resample_noop_at_16k() -> None:
    audio = np.linspace(-0.2, 0.2, 1600, dtype=np.float32)
    out = resample_mono(audio, 16_000, 16_000)
    np.testing.assert_array_equal(out, audio)


def test_stereo_is_mixed_before_resample() -> None:
    left = np.ones(800, dtype=np.float32)
    right = np.zeros(800, dtype=np.float32)
    stereo = np.stack([left, right], axis=1)
    out = resample_mono(stereo, 16_000, 16_000)
    assert out.shape == (800,)
    np.testing.assert_allclose(out, 0.5, atol=1e-6)


def test_short_clip_is_one_padded_window() -> None:
    audio = np.ones(4_000, dtype=np.float32)
    windows = sliding_windows(audio, window=64_000, hop=32_000)
    assert len(windows) == 1
    assert windows[0][0] == 0
    assert windows[0][1].shape[0] == 16_000


def test_exact_window_is_not_split() -> None:
    audio = np.arange(64_000, dtype=np.float32)
    windows = sliding_windows(audio)
    assert len(windows) == 1
    assert windows[0][1].shape[0] == 64_000


def test_long_clip_uses_hop_and_covers_tail() -> None:
    audio = np.arange(100_000, dtype=np.float32)
    windows = sliding_windows(audio, window=64_000, hop=32_000)
    starts = [start for start, _ in windows]
    assert starts[0] == 0
    assert starts[-1] == 100_000 - 64_000
    assert all(chunk.shape[0] == 64_000 for _, chunk in windows)
    # 2 s hop on a 6.25 s clip: 0, 32000, and the tail start 36000.
    assert starts == [0, 32_000, 36_000]


def test_normalize_window_zero_mean_unit_variance() -> None:
    rng = np.random.default_rng(0)
    window = rng.normal(3.0, 2.5, size=16_000).astype(np.float32)
    normed = normalize_window(window)
    assert abs(float(normed.mean())) < 1e-5
    assert abs(float(normed.std()) - 1.0) < 1e-3


def test_shipped_gate_defaults() -> None:
    from voiceshield_infer.constants import BLOCK_THRESHOLD, STEP_UP_THRESHOLD

    assert STEP_UP_THRESHOLD == 0.83
    assert BLOCK_THRESHOLD == 0.93
    assert gate_for_probability(0.82) == "ALLOW"
    assert gate_for_probability(0.83) == "STEP-UP CHALLENGE"
    assert gate_for_probability(0.93) == "BLOCK & ESCALATE"


def test_gate_thresholds() -> None:
    assert gate_for_probability(0.10, step_up=0.35, block=0.70) == "ALLOW"
    assert gate_for_probability(0.35, step_up=0.35, block=0.70) == "STEP-UP CHALLENGE"
    assert gate_for_probability(0.69, step_up=0.35, block=0.70) == "STEP-UP CHALLENGE"
    assert gate_for_probability(0.70, step_up=0.35, block=0.70) == "BLOCK & ESCALATE"
    assert risk_from_probability(0.704) == 70
    assert risk_from_probability(-0.2) == 0
    assert risk_from_probability(1.4) == 100


def test_aggregation_mean_and_max() -> None:
    assert aggregate_probabilities([0.2, 0.8], "mean") == 0.5
    assert aggregate_probabilities([0.2, 0.8], "max") == 0.8
