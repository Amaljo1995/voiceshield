"""Narrowband telephony channel used for training augmentation and eval.

The fixed eval condition is:
8 kHz resample, 300-3400 Hz band-pass, G.711 mu-law, then back to 16 kHz.

Training augmentation may also use A-law, AMR-NB when the local encoder is
built, mild additive noise, and a short synthetic reverb.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

EVAL_SAMPLE_RATE = 16_000
NARROW_RATE = 8_000
BAND_LOW_HZ = 300.0
BAND_HIGH_HZ = 3400.0

_AMR_BIN = Path(__file__).resolve().parents[2] / "benchmarks" / "native" / "amrnb_roundtrip"


def _to_mono(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)


def resample_to(samples: np.ndarray, sample_rate: int, target_rate: int) -> np.ndarray:
    audio = _to_mono(samples)
    if sample_rate == target_rate:
        return audio
    gcd = int(np.gcd(sample_rate, target_rate))
    out = resample_poly(audio, target_rate // gcd, sample_rate // gcd)
    return np.ascontiguousarray(out.astype(np.float32))


def bandpass_narrowband(samples_8k: np.ndarray) -> np.ndarray:
    sos = butter(4, [BAND_LOW_HZ, BAND_HIGH_HZ], btype="bandpass", fs=NARROW_RATE, output="sos")
    filtered = sosfiltfilt(sos, samples_8k).astype(np.float32)
    return np.ascontiguousarray(filtered)


def _mulaw_roundtrip(samples: np.ndarray) -> np.ndarray:
    x = np.clip(samples, -1.0, 1.0)
    mu = 255.0
    compressed = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    quantized = np.round((compressed + 1.0) * 127.5) / 127.5 - 1.0
    restored = np.sign(quantized) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quantized) - 1.0)
    return restored.astype(np.float32)


def _alaw_roundtrip(samples: np.ndarray) -> np.ndarray:
    x = np.clip(samples, -1.0, 1.0)
    a = 87.6
    abs_x = np.maximum(np.abs(x), 1e-12)
    compressed = np.where(
        abs_x < 1.0 / a,
        a * abs_x / (1.0 + np.log(a)),
        (1.0 + np.log(a * abs_x)) / (1.0 + np.log(a)),
    )
    compressed = np.sign(x) * compressed
    quantized = np.round((compressed + 1.0) * 127.5) / 127.5 - 1.0
    abs_q = np.abs(quantized)
    restored = np.where(
        abs_q < 1.0 / (1.0 + np.log(a)),
        abs_q * (1.0 + np.log(a)) / a,
        np.exp(abs_q * (1.0 + np.log(a)) - 1.0) / a,
    )
    return (np.sign(quantized) * restored).astype(np.float32)


def amr_encoder_available() -> bool:
    return _AMR_BIN.is_file()


def _amrnb_roundtrip(samples_8k: np.ndarray) -> np.ndarray:
    if not amr_encoder_available():
        raise RuntimeError("AMR-NB encoder is not built")
    pcm = np.clip(samples_8k, -1.0, 1.0)
    pcm_i16 = (pcm * 32767.0).astype(np.int16)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.s16le"
        dst = Path(tmp) / "out.s16le"
        src.write_bytes(pcm_i16.tobytes())
        subprocess.run([str(_AMR_BIN), str(src), str(dst)], check=True)
        decoded = np.frombuffer(dst.read_bytes(), dtype=np.int16).astype(np.float32) / 32767.0
    if decoded.shape[0] < samples_8k.shape[0]:
        decoded = np.pad(decoded, (0, samples_8k.shape[0] - decoded.shape[0]))
    return decoded[: samples_8k.shape[0]].astype(np.float32)


def _add_noise(samples: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = float(np.mean(samples**2)) + 1e-12
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=samples.shape).astype(np.float32)
    return (samples + noise).astype(np.float32)


def _short_reverb(samples: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    delay = int(rng.integers(80, 240))
    decay = float(rng.uniform(0.15, 0.35))
    out = samples.copy()
    if delay < out.shape[0]:
        out[delay:] += decay * samples[:-delay]
    peak = float(np.max(np.abs(out))) + 1e-9
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32)


def apply_telephony(
    samples: np.ndarray,
    sample_rate: int,
    codec: str = "mulaw",
    noise_snr_db: float | None = None,
    reverb: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Return 16 kHz audio after a narrowband phone channel."""
    rng = np.random.default_rng(seed)
    narrow = resample_to(samples, sample_rate, NARROW_RATE)
    narrow = bandpass_narrowband(narrow)
    if codec == "mulaw":
        narrow = _mulaw_roundtrip(narrow)
    elif codec == "alaw":
        narrow = _alaw_roundtrip(narrow)
    elif codec == "amrnb":
        narrow = _amrnb_roundtrip(narrow)
    elif codec == "none":
        pass
    else:
        raise ValueError(f"unknown codec {codec}")
    if noise_snr_db is not None:
        narrow = _add_noise(narrow, noise_snr_db, rng)
    if reverb:
        narrow = _short_reverb(narrow, rng)
    wide = resample_to(narrow, NARROW_RATE, EVAL_SAMPLE_RATE)
    return np.clip(wide, -1.0, 1.0).astype(np.float32)


def eval_telephony(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Fixed telephony condition used in the published benchmarks."""
    return apply_telephony(samples, sample_rate, codec="mulaw", noise_snr_db=None, reverb=False)


def augment_telephony(samples: np.ndarray, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    codecs = ["mulaw", "alaw"]
    if amr_encoder_available():
        codecs.append("amrnb")
    codec = str(rng.choice(codecs))
    snr = float(rng.uniform(18.0, 32.0)) if rng.random() < 0.7 else None
    reverb = bool(rng.random() < 0.4)
    seed = int(rng.integers(0, 2**31 - 1))
    return apply_telephony(samples, sample_rate, codec=codec, noise_snr_db=snr, reverb=reverb, seed=seed)
