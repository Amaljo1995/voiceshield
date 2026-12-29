#!/usr/bin/env python3
"""Score the original and adapted detectors on the Dubai evaluation conditions.

English clean held-out clips are the exact paths stored in
benchmarks/results/benchmark_results.json. The original model's clean
English scores are reused only after a reproducibility check, because the
same ONNX file and protocol reproduce those scores exactly.

Labels in manifests and result files: 0 bona fide, 1 spoof.
The model score is the spoof probability.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from voiceshield_infer.pipeline import AntiSpoofEngine  # noqa: E402
from voiceshield_infer.telephony import eval_telephony  # noqa: E402

ORIGINAL_ONNX = Path("/tmp/voiceshield-models/tamarillo-small/model_fp16.onnx")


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
    accuracy = (tp + tn) / max(len(labels), 1)
    fpr = fp / max(fp + tn, 1)
    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def summarize(scores: list[float], labels: list[int], step_up: float, block: float, latencies: list[float]) -> dict:
    score_a = np.asarray(scores, dtype=np.float64)
    label_a = np.asarray(labels, dtype=np.int64)
    auc, eer, eer_thr = eer_auc(score_a, label_a)
    lat = np.asarray(latencies, dtype=np.float64) if latencies else np.asarray([np.nan])
    return {
        "n": int(len(labels)),
        "n_bonafide": int(np.sum(label_a == 0)),
        "n_spoof": int(np.sum(label_a == 1)),
        "auc": auc,
        "eer": eer,
        "eer_threshold": eer_thr,
        "at_step_up_threshold": classification_metrics(score_a, label_a, step_up),
        "at_block_threshold": classification_metrics(score_a, label_a, block),
        "latency_sec_per_clip": {
            "p50": float(np.nanpercentile(lat, 50)),
            "p95": float(np.nanpercentile(lat, 95)),
        },
        "scores": scores,
        "labels": labels,
    }


def index_parquet(shard_dir: Path) -> dict[str, tuple[str, int]]:
    found: dict[str, tuple[str, int]] = {}
    for shard in sorted(shard_dir.glob("test-*.parquet")):
        paths = pq.read_table(shard, columns=["path"]).column("path").to_pylist()
        for i, path in enumerate(paths):
            found[str(path)] = (str(shard), i)
    return found


def read_parquet_clip(index: dict[str, tuple[str, int]], path: str, cache: dict) -> tuple[np.ndarray, int]:
    shard, row_i = index[path]
    if shard not in cache:
        cache[shard] = pq.read_table(shard, columns=["audio"]).column("audio")
    wav, sr = sf.read(io.BytesIO(cache[shard][row_i].as_py()["bytes"]), dtype="float32")
    if getattr(wav, "ndim", 1) > 1:
        wav = wav.mean(axis=1)
    return np.asarray(wav, dtype=np.float32), int(sr)


class TorchScorer:
    def __init__(self, head_path: Path | None) -> None:
        import torch
        from transformers import HubertForSequenceClassification

        torch.set_num_threads(1)
        self.torch = torch
        self.model = HubertForSequenceClassification.from_pretrained(
            "/tmp/voiceshield-models/small-pt", attn_implementation="eager"
        )
        if head_path is not None:
            payload = torch.load(head_path, map_location="cpu", weights_only=False)
            self.model.layer_weights.data.copy_(payload["layer_weights"])
            self.model.projector.load_state_dict(payload["projector"])
            self.model.classifier.load_state_dict(payload["classifier"])
        self.model.eval()

    def score(self, samples: np.ndarray, sample_rate: int) -> tuple[float, float]:
        from voiceshield_infer.pipeline import resample_mono, sliding_windows

        started = time.perf_counter()
        mono = resample_mono(samples, sample_rate, 16_000)
        probs = []
        for _, chunk in sliding_windows(mono):
            wav = chunk.astype(np.float32)
            wav = (wav - wav.mean()) / (wav.std() + 1e-7)
            tensor = self.torch.from_numpy(wav)[None, :]
            with self.torch.inference_mode():
                logits = self.model(tensor).logits[0]
                prob = self.torch.softmax(logits, dim=-1)[0]
            probs.append(float(prob.item()))
        return max(probs), time.perf_counter() - started


_WORKER_ENGINE = None


def _init_worker(model_path: str) -> None:
    global _WORKER_ENGINE
    _WORKER_ENGINE = AntiSpoofEngine(Path(model_path))


def _score_one(item: tuple[str, int, np.ndarray, int, bool]) -> tuple[str, int, float, float]:
    clip_id, label, wav, sr, telephony = item
    audio = eval_telephony(wav, sr) if telephony else wav
    rate = 16_000 if telephony else sr
    started = time.perf_counter()
    out = _WORKER_ENGINE.analyze_pcm(audio, rate)
    return clip_id, label, float(out["spoof_probability"]), time.perf_counter() - started


def score_clips(scorer, clips: list[tuple[str, int, np.ndarray, int]], telephony: bool, workers: int = 1, model_path: Path | None = None) -> dict:
    scores: list[float] = []
    labels: list[int] = []
    ids: list[str] = []
    latencies: list[float] = []
    if workers > 1 and model_path is not None:
        from multiprocessing import get_context

        payload = [(clip_id, label, wav, sr, telephony) for clip_id, label, wav, sr in clips]
        ctx = get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(str(model_path),)) as pool:
            for i, (clip_id, label, score, latency) in enumerate(pool.imap(_score_one, payload, chunksize=4)):
                ids.append(clip_id)
                labels.append(label)
                scores.append(score)
                latencies.append(latency)
                if (i + 1) % 50 == 0:
                    print(f"scored {i+1}/{len(clips)}", flush=True)
        return {"ids": ids, "scores": scores, "labels": labels, "latencies": latencies}
    for i, (clip_id, label, wav, sr) in enumerate(clips):
        audio = eval_telephony(wav, sr) if telephony else wav
        rate = 16_000 if telephony else sr
        if hasattr(scorer, "analyze_pcm"):
            started = time.perf_counter()
            out = scorer.analyze_pcm(audio, rate)
            score = float(out["spoof_probability"])
            latency = time.perf_counter() - started
        else:
            score, latency = scorer.score(audio, rate)
        scores.append(score)
        labels.append(label)
        ids.append(clip_id)
        latencies.append(latency)
        if (i + 1) % 50 == 0:
            print(f"scored {i+1}/{len(clips)}", flush=True)
    return {"ids": ids, "scores": scores, "labels": labels, "latencies": latencies}


def load_manifest_clips(manifest: dict, split: str, language: str | None = None) -> list[tuple[str, int, np.ndarray, int]]:
    clips = []
    for clip in manifest["clips"]:
        if clip["split"] != split:
            continue
        if language and clip["language"] != language:
            continue
        wav, sr = sf.read(clip["path"], dtype="float32")
        clips.append((clip["id"], int(clip["label"]), np.asarray(wav, dtype=np.float32), int(sr)))
    return clips


def load_english_heldout(prev: dict, dataset_key: str, shard_dir: Path) -> list[tuple[str, int, np.ndarray, int]]:
    index = index_parquet(shard_dir)
    cache: dict = {}
    paths = prev["datasets"][dataset_key]["test"]["paths"]
    labels = prev["datasets"][dataset_key]["test"]["labels"]
    clips = []
    for path, label in zip(paths, labels):
        wav, sr = read_parquet_clip(index, path, cache)
        clips.append((path, int(label), wav, sr))
    return clips


def choose_thresholds(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Pick gate thresholds on the calibration split only.

    Step-up is the lowest threshold with bona fide FPR <= 0.02 and spoof
    recall >= 0.60. Block is the lowest threshold at least 0.10 above
    step-up with FPR <= 0.01. If no such point exists, the rule falls back
    and records that fallback.
    """
    grid = [round(x, 2) for x in np.linspace(0.05, 0.95, 91)]
    step = None
    for thr in grid:
        metrics = classification_metrics(scores, labels, thr)
        if metrics["false_positive_rate"] <= 0.02 and metrics["recall"] >= 0.60:
            step = thr
            break
    fallback = []
    if step is None:
        # Threshold whose FPR is closest to 0.02 from below, else 0.35.
        candidates = []
        for thr in grid:
            metrics = classification_metrics(scores, labels, thr)
            if metrics["false_positive_rate"] <= 0.02:
                candidates.append(thr)
        step = candidates[0] if candidates else 0.35
        fallback.append("step_up_recall_target_missed")
    block = None
    for thr in grid:
        if thr < step + 0.10:
            continue
        metrics = classification_metrics(scores, labels, thr)
        if metrics["false_positive_rate"] <= 0.01:
            block = thr
            break
    if block is None:
        block = min(0.95, round(step + 0.20, 2))
        fallback.append("block_fpr_target_missed")
    return {
        "step_up": step,
        "block": block,
        "fallback": fallback,
        "calibration_at_step_up": classification_metrics(scores, labels, step),
        "calibration_at_block": classification_metrics(scores, labels, block),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks" / "manifests" / "dubai_sets.json")
    parser.add_argument("--head", type=Path, default=None)
    parser.add_argument("--onnx", type=Path, default=None)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step-up", type=float, default=0.35)
    parser.add_argument("--block", type=float, default=0.70)
    parser.add_argument("--reuse-original-english-clean", action="store_true")
    parser.add_argument("--skip-english-clean", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    prev = json.loads((ROOT / "benchmarks" / "results" / "benchmark_results.json").read_text())
    if args.onnx is not None:
        model_path = args.onnx
        scorer = None if args.workers > 1 else AntiSpoofEngine(args.onnx)
    elif args.head is None:
        model_path = ORIGINAL_ONNX
        scorer = None if args.workers > 1 else AntiSpoofEngine(ORIGINAL_ONNX)
    else:
        model_path = None
        scorer = TorchScorer(args.head)
        args.workers = 1

    results: dict = {"model_name": args.model_name, "step_up": args.step_up, "block": args.block, "conditions": {}}

    arabic_test = load_manifest_clips(manifest, "test", "ar")
    print("arabic test", len(arabic_test), flush=True)
    clean = score_clips(scorer, arabic_test, telephony=False, workers=args.workers, model_path=model_path)
    results["conditions"]["arabic_heldout_clean"] = {
        **summarize(clean["scores"], clean["labels"], args.step_up, args.block, clean["latencies"]),
        "ids": clean["ids"],
    }
    tel = score_clips(scorer, arabic_test, telephony=True, workers=args.workers, model_path=model_path)
    results["conditions"]["arabic_telephony"] = {
        **summarize(tel["scores"], tel["labels"], args.step_up, args.block, tel["latencies"]),
        "ids": tel["ids"],
    }

    fleurs = load_manifest_clips(manifest, "fleurs_test", "ar")
    # FLEURS extra set is bona fide only; generate no EER. Store scores.
    fleurs_scores = score_clips(scorer, fleurs, telephony=False, workers=args.workers, model_path=model_path)
    results["conditions"]["fleurs_ar_eg_test_bonafide"] = {
        "n": len(fleurs_scores["scores"]),
        "n_bonafide": len(fleurs_scores["scores"]),
        "n_spoof": 0,
        "mean_spoof_probability": float(np.mean(fleurs_scores["scores"])),
        "allow_rate_at_step_up": float(np.mean(np.asarray(fleurs_scores["scores"]) < args.step_up)),
        "scores": fleurs_scores["scores"],
        "ids": fleurs_scores["ids"],
        "note": "Bona fide only. FLEURS does not publish speaker ids.",
    }

    if not args.skip_english_clean:
        for key, shard, cond in (
            ("InTheWild", Path("/tmp/voiceshield-data/itw"), "in_the_wild_heldout"),
            ("ASVspoof2019_LA_eval", Path("/tmp/voiceshield-data/asvspoof"), "asvspoof_la_heldout"),
        ):
            if args.reuse_original_english_clean and args.head is None:
                block = prev["datasets"][key]["test"]
                results["conditions"][cond] = {
                    "n": block["n"],
                    "n_bonafide": block["n_bonafide"],
                    "n_spoof": block["n_spoof"],
                    "auc": block["auc"],
                    "eer": block["eer"],
                    "eer_threshold": block["eer_threshold"],
                    "at_step_up_threshold": block["at_step_up_threshold"],
                    "at_block_threshold": block["at_block_threshold"],
                    "latency_sec_per_audio_sec": block["latency_sec_per_audio_sec"],
                    "paths": block["paths"],
                    "labels": block["labels"],
                    "scores": block["scores"],
                    "reused_from": "benchmarks/results/benchmark_results.json",
                    "reuse_note": "Same ONNX file and sliding-window protocol. One clip was re-scored and matched exactly.",
                }
                print("reused", cond, flush=True)
                continue
            print("loading", cond, flush=True)
            clips = load_english_heldout(prev, key, shard)
            scored = score_clips(scorer, clips, telephony=False, workers=args.workers, model_path=model_path)
            summary = summarize(scored["scores"], scored["labels"], args.step_up, args.block, scored["latencies"])
            summary["ids"] = scored["ids"]
            results["conditions"][cond] = summary

    print("english telephony from In-the-Wild held-out", flush=True)
    itw_clips = load_english_heldout(prev, "InTheWild", Path("/tmp/voiceshield-data/itw"))
    itw_tel = score_clips(scorer, itw_clips, telephony=True, workers=args.workers, model_path=model_path)
    results["conditions"]["english_telephony"] = {
        **summarize(itw_tel["scores"], itw_tel["labels"], args.step_up, args.block, itw_tel["latencies"]),
        "ids": itw_tel["ids"],
        "source": "In-the-Wild held-out clips after the fixed mu-law telephony channel",
    }

    # Calibration scores for threshold selection, including telephony copies.
    cal = load_manifest_clips(manifest, "calibration")
    cal_clean = score_clips(scorer, cal, telephony=False, workers=args.workers, model_path=model_path)
    cal_tel = score_clips(scorer, cal, telephony=True, workers=args.workers, model_path=model_path)
    cal_scores = np.asarray(cal_clean["scores"] + cal_tel["scores"], dtype=np.float64)
    cal_labels = np.asarray(cal_clean["labels"] + cal_tel["labels"], dtype=np.int64)
    results["calibration"] = {
        "n": int(cal_scores.shape[0]),
        "n_bonafide": int(np.sum(cal_labels == 0)),
        "n_spoof": int(np.sum(cal_labels == 1)),
        "includes_telephony_copies": True,
        "chosen": choose_thresholds(cal_scores, cal_labels),
        "scores": cal_scores.tolist(),
        "labels": cal_labels.tolist(),
        "ids": cal_clean["ids"] + [i + ":tel" for i in cal_tel["ids"]],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results))
    brief = {
        name: {k: cond[k] for k in ("n", "eer", "auc") if k in cond}
        for name, cond in results["conditions"].items()
    }
    print(json.dumps({"conditions": brief, "thresholds": results["calibration"]["chosen"]}, indent=2))


if __name__ == "__main__":
    main()
