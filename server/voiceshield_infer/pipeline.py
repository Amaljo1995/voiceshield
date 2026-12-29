"""Resample, window, score, and gate a waveform with the frozen ONNX model."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

from .constants import (
    AGGREGATION,
    BLOCK_THRESHOLD,
    HOP_SAMPLES,
    MAX_DURATION_SEC,
    MIN_SAMPLES,
    MODEL_FILE,
    MODEL_ID,
    MODEL_REVISION,
    STEP_UP_THRESHOLD,
    TARGET_SAMPLE_RATE,
    WINDOW_SAMPLES,
)

GateVerdict = str


def gate_for_probability(
    spoof_probability: float,
    step_up: float = STEP_UP_THRESHOLD,
    block: float = BLOCK_THRESHOLD,
) -> GateVerdict:
    if spoof_probability >= block:
        return "BLOCK & ESCALATE"
    if spoof_probability >= step_up:
        return "STEP-UP CHALLENGE"
    return "ALLOW"


def risk_from_probability(spoof_probability: float) -> int:
    clipped = min(1.0, max(0.0, float(spoof_probability)))
    return int(round(clipped * 100))


def to_mono(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)


def resample_mono(samples: np.ndarray, sample_rate: int, target_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    audio = to_mono(samples)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if sample_rate == target_rate:
        return audio
    # Integer-ratio polyphase resampling keeps the timeline stable for windowing.
    gcd = np.gcd(sample_rate, target_rate)
    up = target_rate // gcd
    down = sample_rate // gcd
    resampled = resample_poly(audio, up, down).astype(np.float32)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def pad_short(samples: np.ndarray, min_samples: int = MIN_SAMPLES) -> np.ndarray:
    if samples.shape[0] >= min_samples:
        return samples
    if samples.shape[0] == 0:
        return np.zeros(min_samples, dtype=np.float32)
    return np.pad(samples, (0, min_samples - samples.shape[0])).astype(np.float32)


def sliding_windows(
    samples: np.ndarray,
    window: int = WINDOW_SAMPLES,
    hop: int = HOP_SAMPLES,
) -> list[tuple[int, np.ndarray]]:
    audio = pad_short(np.asarray(samples, dtype=np.float32).reshape(-1))
    if audio.shape[0] <= window:
        return [(0, audio)]
    starts = list(range(0, audio.shape[0] - window + 1, hop))
    last = audio.shape[0] - window
    if starts[-1] != last:
        starts.append(last)
    return [(start, audio[start : start + window]) for start in starts]


def normalize_window(window: np.ndarray) -> np.ndarray:
    audio = np.asarray(window, dtype=np.float32).reshape(-1)
    mean = float(audio.mean())
    var = float(audio.var())
    normed = (audio - mean) / np.sqrt(var + 1e-7)
    return np.ascontiguousarray(normed, dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    values = values - values.max()
    exp = np.exp(values)
    return exp / exp.sum()


def aggregate_probabilities(probabilities: list[float], method: str = AGGREGATION) -> float:
    if not probabilities:
        raise ValueError("no window scores to aggregate")
    arr = np.asarray(probabilities, dtype=np.float64)
    if method == "mean":
        return float(arr.mean())
    if method == "max":
        return float(arr.max())
    raise ValueError(f"unknown aggregation {method}")


def decode_audio_bytes(payload: bytes) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
    return to_mono(np.asarray(audio)), int(sample_rate)


def default_model_path() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "models" / "voiceshield-dubai.fp16.onnx",
        here.parents[2] / "public" / "__cursor" / "assets" / "models" / "voiceshield-dubai.fp16.onnx",
        Path("/tmp/voiceshield-models/dubai-interp/voiceshield-dubai.fp16.onnx"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "ONNX weights not found. Run: python3 scripts/install_model.py"
    )


@dataclass
class WindowScore:
    start_sec: float
    end_sec: float
    spoof_probability: float


class AntiSpoofEngine:
    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path else default_model_path()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def score_window(self, window: np.ndarray) -> float:
        features = normalize_window(window)[None, :]
        logits = self.session.run(None, {self.input_name: features})[0][0]
        # Index 0 is the spoof / fake class on this checkpoint.
        return float(softmax(logits)[0])

    def analyze_pcm(self, samples: np.ndarray, sample_rate: int) -> dict:
        started = time.perf_counter()
        mono = resample_mono(samples, sample_rate, TARGET_SAMPLE_RATE)
        duration = mono.shape[0] / TARGET_SAMPLE_RATE
        if duration > MAX_DURATION_SEC:
            raise ValueError(f"clip longer than {MAX_DURATION_SEC:.0f} seconds")
        windows = sliding_windows(mono)
        scored: list[WindowScore] = []
        for start, chunk in windows:
            probability = self.score_window(chunk)
            end = min(mono.shape[0], start + chunk.shape[0])
            scored.append(
                WindowScore(
                    start_sec=round(start / TARGET_SAMPLE_RATE, 3),
                    end_sec=round(end / TARGET_SAMPLE_RATE, 3),
                    spoof_probability=probability,
                )
            )
        spoof_probability = aggregate_probabilities([w.spoof_probability for w in scored])
        latency_ms = (time.perf_counter() - started) * 1000
        return {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_file": MODEL_FILE,
            "runtime": "onnxruntime-cpu",
            "sample_rate": TARGET_SAMPLE_RATE,
            "source_sample_rate": int(sample_rate),
            "duration_sec": round(duration, 3),
            "spoof_probability": spoof_probability,
            "risk_score": risk_from_probability(spoof_probability),
            "gate": gate_for_probability(spoof_probability),
            "aggregation": AGGREGATION,
            "step_up_threshold": STEP_UP_THRESHOLD,
            "block_threshold": BLOCK_THRESHOLD,
            "windows": [
                {
                    "start_sec": w.start_sec,
                    "end_sec": w.end_sec,
                    "spoof_probability": w.spoof_probability,
                }
                for w in scored
            ],
            "latency_ms": round(latency_ms, 2),
        }


_ENGINE: AntiSpoofEngine | None = None


def get_engine() -> AntiSpoofEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = AntiSpoofEngine()
    return _ENGINE


def analyze_pcm(samples: np.ndarray, sample_rate: int) -> dict:
    return get_engine().analyze_pcm(samples, sample_rate)
