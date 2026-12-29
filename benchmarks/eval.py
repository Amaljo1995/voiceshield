#!/usr/bin/env python3
"""Reproduce VoiceShield anti-spoofing benchmarks.

Downloads are not bundled. Point --asv-dir and --itw-dir at unpacked
SpeechAntiSpoofingBenchmarks parquet folders, or pass --download to fetch them.

Example:
  python3 benchmarks/eval.py --download --out benchmarks/results
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from voiceshield_infer.constants import (  # noqa: E402
    AGGREGATION,
    BLOCK_THRESHOLD,
    MODEL_ID,
    MODEL_REVISION,
    STEP_UP_THRESHOLD,
)
from voiceshield_infer.pipeline import AntiSpoofEngine, default_model_path  # noqa: E402

ASV_BASE = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA/resolve/main/data"
ITW_BASE = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild/resolve/main/data"
CALIB_SEED = 11
TEST_SEED = 20261229
CALIB_EACH = 250
TEST_EACH = 1500


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return
    print(f"download {url}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def ensure_dataset(kind: str, dest: Path) -> None:
    if kind == "asv":
        download(f"{ASV_BASE}/labels.parquet", dest / "labels.parquet")
        for i in range(9):
            name = f"test-{i:05d}-of-00009.parquet"
            download(f"{ASV_BASE}/{name}", dest / name)
    else:
        download(f"{ITW_BASE}/labels.parquet", dest / "labels.parquet")
        for i in range(8):
            name = f"test-{i:05d}-of-00008.parquet"
            download(f"{ITW_BASE}/{name}", dest / name)


def list_index(shard_dir: Path) -> list[tuple[str, int, str, int]]:
    rows: list[tuple[str, int, str, int]] = []
    for shard in sorted(shard_dir.glob("test-*.parquet")):
        table = pq.read_table(shard, columns=["path", "label"])
        paths = table.column("path").to_pylist()
        labels = table.column("label").to_pylist()
        for i, (path, label) in enumerate(zip(paths, labels)):
            rows.append((str(shard), i, str(path), int(label)))
    return rows


def sample_excluding(
    rows: list[tuple[str, int, str, int]],
    n_each: int,
    seed: int,
    blocked: set[tuple[str, int]],
) -> list[tuple[str, int, str, int]]:
    rng = np.random.default_rng(seed)
    chosen: list[tuple[str, int, str, int]] = []
    for label in (0, 1):
        pool = [row for row in rows if row[3] == label and (row[0], row[1]) not in blocked]
        if len(pool) < n_each:
            raise SystemExit(f"not enough class {label} rows: {len(pool)} < {n_each}")
        picks = rng.choice(len(pool), size=n_each, replace=False)
        chosen.extend(pool[int(i)] for i in picks)
    chosen.sort(key=lambda row: (row[0], row[1]))
    return chosen


def decode(items: list[tuple[str, int, str, int]]) -> list[tuple[str, int, np.ndarray]]:
    by_shard: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    for shard, row_i, path, label in items:
        by_shard[shard].append((row_i, path, label))
    decoded: list[tuple[str, int, np.ndarray]] = []
    for shard, rows in by_shard.items():
        column = pq.read_table(shard, columns=["audio"]).column("audio")
        for row_i, path, label in rows:
            wav, sample_rate = sf.read(io.BytesIO(column[row_i].as_py()["bytes"]), dtype="float32")
            if getattr(wav, "ndim", 1) > 1:
                wav = wav.mean(axis=1)
            if sample_rate != 16_000:
                raise SystemExit(f"{path} sample rate {sample_rate}")
            decoded.append((path, label, np.asarray(wav, dtype=np.float32)))
    return decoded


def eer_auc(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    auc = (ranks[labels == 1].sum() - len(positives) * (len(positives) + 1) / 2.0) / (
        len(positives) * len(negatives)
    )
    best: tuple[float, float, float] | None = None
    for threshold in np.unique(scores):
        far = float(np.mean(negatives >= threshold))
        frr = float(np.mean(positives < threshold))
        gap = abs(far - frr)
        eer = (far + frr) / 2.0
        if best is None or gap < best[0] or (gap == best[0] and eer < best[1]):
            best = (gap, eer, float(threshold))
    assert best is not None
    return float(auc), float(best[1]), float(best[2])


def classification_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tp = int(np.sum(pred & (labels == 1)))
    fp = int(np.sum(pred & (labels == 0)))
    tn = int(np.sum(~pred & (labels == 0)))
    fn = int(np.sum(~pred & (labels == 1)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / max(fp + tn, 1),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def score_split(engine: AntiSpoofEngine, decoded: list[tuple[str, int, np.ndarray]]) -> dict:
    # Warmup so the first measured clip is not a cold start.
    engine.analyze_pcm(decoded[0][2], 16_000)
    scores: list[float] = []
    labels: list[int] = []
    latency_per_sec: list[float] = []
    paths: list[str] = []
    started = time.perf_counter()
    for index, (path, label, wav) in enumerate(decoded):
        result = engine.analyze_pcm(wav, 16_000)
        duration = max(len(wav) / 16_000, 1e-6)
        scores.append(float(result["spoof_probability"]))
        labels.append(int(label))
        latency_per_sec.append((result["latency_ms"] / 1000.0) / duration)
        paths.append(path)
        if (index + 1) % 100 == 0:
            print(f"  scored {index + 1}/{len(decoded)} in {time.perf_counter() - started:.0f}s", flush=True)
    score_arr = np.asarray(scores, dtype=np.float64)
    label_arr = np.asarray(labels, dtype=np.int32)
    latency = np.asarray(latency_per_sec, dtype=np.float64)
    auc, eer, eer_threshold = eer_auc(score_arr, label_arr)
    return {
        "n": len(labels),
        "n_bonafide": int(np.sum(label_arr == 0)),
        "n_spoof": int(np.sum(label_arr == 1)),
        "auc": auc,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "at_step_up_threshold": classification_metrics(score_arr, label_arr, STEP_UP_THRESHOLD),
        "at_block_threshold": classification_metrics(score_arr, label_arr, BLOCK_THRESHOLD),
        "latency_sec_per_audio_sec": {
            "p50": float(np.median(latency)),
            "p95": float(np.percentile(latency, 95)),
        },
        "wall_sec": time.perf_counter() - started,
        "paths": paths,
        "labels": labels,
        "scores": scores,
    }


def choose_thresholds(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Exploratory cuts on the calibration split only.

    The served gate does not use these automatic cuts. A 5% FPR step-up and a
    95% precision block landed almost on top of each other, which collapses the
    step-up band. The app keeps the calibration-checked cuts 0.35 and 0.70.
    """
    negatives = scores[labels == 0]
    candidates = np.unique(np.concatenate([scores, np.array([0.0, 1.0])]))
    step = 1.0
    for threshold in candidates:
        fpr = float(np.mean(negatives >= threshold))
        if fpr <= 0.05:
            step = float(threshold)
            break
    block = 1.0
    for threshold in candidates:
        metrics = classification_metrics(scores, labels, float(threshold))
        if metrics["precision"] >= 0.95 and metrics["tp"] + metrics["fp"] > 0:
            block = float(threshold)
            break
    if block < step:
        block = step
    return {
        "step_up_threshold": step,
        "block_threshold": block,
        "step_up_calibration": classification_metrics(scores, labels, step),
        "block_calibration": classification_metrics(scores, labels, block),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asv-dir", type=Path, default=Path("/tmp/voiceshield-data/asvspoof"))
    parser.add_argument("--itw-dir", type=Path, default=Path("/tmp/voiceshield-data/itw"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results")
    parser.add_argument("--test-each", type=int, default=TEST_EACH)
    parser.add_argument("--calib-each", type=int, default=CALIB_EACH)
    args = parser.parse_args()

    if args.download:
        ensure_dataset("asv", args.asv_dir)
        ensure_dataset("itw", args.itw_dir)

    engine = AntiSpoofEngine(default_model_path())
    args.out.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_path": str(engine.model_path),
        "protocol": {
            "sample_rate": 16000,
            "window_samples": 64000,
            "hop_samples": 32000,
            "aggregation": AGGREGATION,
            "score": "spoof probability, class index 0 after softmax",
            "label_map": {"0": "bonafide", "1": "spoof"},
        },
        "seeds": {"calibration": CALIB_SEED, "test": TEST_SEED},
        "note": "Built-in VoiceShield demo WAVs are synthetic and are not part of these benchmarks.",
        "datasets": {},
    }

    pooled_scores: list[float] = []
    pooled_labels: list[int] = []
    calibration_ids: dict[str, list[list[str | int]]] = {}

    for name, directory in (
        ("ASVspoof2019_LA_eval", args.asv_dir),
        ("InTheWild", args.itw_dir),
    ):
        print(f"index {name}", flush=True)
        rows = list_index(directory)
        calib_items = sample_excluding(rows, args.calib_each, CALIB_SEED, set())
        blocked = {(shard, row_i) for shard, row_i, _, _ in calib_items}
        print(f"calibration {name} n={len(calib_items)} pool={len(rows)}", flush=True)
        calib_decoded = decode(calib_items)
        calib_result = score_split(engine, calib_decoded)
        pooled_scores.extend(calib_result["scores"])
        pooled_labels.extend(calib_result["labels"])
        calibration_ids[name] = [[shard, row_i, path, label] for shard, row_i, path, label in calib_items]
        report["datasets"][name] = {
            "pool_n": len(rows),
            "calibration": {k: v for k, v in calib_result.items() if k not in ("paths", "labels", "scores")},
        }

    chosen = choose_thresholds(np.asarray(pooled_scores), np.asarray(pooled_labels))
    report["calibration"] = chosen
    report["operating_thresholds_in_code"] = {
        "step_up_threshold": STEP_UP_THRESHOLD,
        "block_threshold": BLOCK_THRESHOLD,
        "aggregation": AGGREGATION,
    }

    for name, directory in (
        ("ASVspoof2019_LA_eval", args.asv_dir),
        ("InTheWild", args.itw_dir),
    ):
        rows = list_index(directory)
        blocked = {(item[0], item[1]) for item in calibration_ids[name]}
        test_items = sample_excluding(rows, args.test_each, TEST_SEED, blocked)
        print(f"test {name} n={len(test_items)}", flush=True)
        decoded = decode(test_items)
        test_result = score_split(engine, decoded)
        report["datasets"][name]["test"] = test_result
        # Write incremental raw results without waiting for the second dataset.
        (args.out / "benchmark_results.json").write_text(json.dumps(report))

    (args.out / "calibration_ids.json").write_text(json.dumps(calibration_ids))
    print(json.dumps(report["calibration"], indent=2))
    print(f"wrote {args.out / 'benchmark_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
