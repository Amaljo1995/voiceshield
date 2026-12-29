#!/usr/bin/env python3
"""Build speaker-disjoint Arabic/English manifests for Dubai adaptation.

Audio is written under --work-dir and is not committed. Manifests record
source ids, speakers, labels, licences, and split membership.

Common Voice Arabic official splits are speaker-disjoint. This script also
checks that the downloaded train, validation, and test client_id sets do
not overlap. FLEURS ar_eg has no speaker ids; it is used only as extra
bona fide audio and is reported with that limitation.

Arabic spoofs are generated, not cloned:
- Piper ar_JO clartts medium, dataset licence CC-BY-4.0
- facebook/mms-tts-ara, licence CC-BY-NC-4.0

English train/calibration clips come from ASVspoof 2019 LA train, whose
speakers are disjoint from the official eval speakers used in the held-out
test. The held-out English clips are the exact paths in
benchmarks/results/benchmark_results.json.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from voiceshield_infer.pipeline import resample_mono  # noqa: E402

SEED = 20261229


def decode_audio(blob: bytes) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(io.BytesIO(blob), dtype="float32")
    if getattr(wav, "ndim", 1) > 1:
        wav = wav.mean(axis=1)
    wav = resample_mono(np.asarray(wav, dtype=np.float32), int(sr), 16_000)
    return wav, 16_000


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(samples, -1.0, 1.0), 16_000, subtype="PCM_16")


def load_cv(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        table = pq.read_table(path, columns=["client_id", "path", "sentence", "audio", "accent"])
        for i in range(table.num_rows):
            sentence = (table.column("sentence")[i].as_py() or "").strip()
            if len(sentence) < 8:
                continue
            rows.append(
                {
                    "client_id": table.column("client_id")[i].as_py(),
                    "path": table.column("path")[i].as_py(),
                    "sentence": sentence,
                    "accent": table.column("accent")[i].as_py() or "",
                    "audio": table.column("audio")[i].as_py()["bytes"],
                    "shard": str(path),
                }
            )
    return rows


def pick_bonafide(rows: list[dict], n: int, max_per_speaker: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    chosen: list[dict] = []
    per: dict[str, int] = {}
    for idx in order:
        row = rows[int(idx)]
        speaker = row["client_id"]
        if per.get(speaker, 0) >= max_per_speaker:
            continue
        chosen.append(row)
        per[speaker] = per.get(speaker, 0) + 1
        if len(chosen) >= n:
            break
    if len(chosen) < n:
        raise SystemExit(f"only {len(chosen)} bona fide clips available, need {n}")
    return chosen


def pick_sentences(rows: list[dict], n: int, seed: int, blocked: set[str]) -> list[dict]:
    rng = np.random.default_rng(seed)
    pool = [row for row in rows if row["sentence"] not in blocked and 12 <= len(row["sentence"]) <= 80]
    if len(pool) < n:
        pool = [row for row in rows if row["sentence"] not in blocked]
    if len(pool) < n:
        raise SystemExit(f"only {len(pool)} sentences, need {n}")
    picks = rng.choice(len(pool), size=n, replace=False)
    return [pool[int(i)] for i in picks]


def synth_piper(voice, text: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".piper.wav")
    with wave.open(str(tmp), "wb") as handle:
        voice.synthesize_wav(text, handle)
    wav, sr = sf.read(tmp, dtype="float32")
    write_wav(dest, resample_mono(wav, sr, 16_000))
    tmp.unlink(missing_ok=True)


def synth_mms(model, tokenizer, text: str, dest: Path) -> None:
    import torch

    inputs = tokenizer(text, return_tensors="pt")
    if inputs["input_ids"].shape[-1] == 0:
        raise RuntimeError(f"MMS tokenizer produced no tokens for: {text}")
    with torch.no_grad():
        wav = model(**inputs).waveform.squeeze().cpu().numpy().astype(np.float32)
    write_wav(dest, wav)


def materialize_cv(rows: list[dict], out_dir: Path, prefix: str, label: int, split: str) -> list[dict]:
    items = []
    for i, row in enumerate(rows):
        clip_id = f"{prefix}_{i:04d}"
        wav_path = out_dir / split / f"{clip_id}.wav"
        if not wav_path.is_file():
            audio, _ = decode_audio(row["audio"])
            write_wav(wav_path, audio)
        items.append(
            {
                "id": clip_id,
                "path": str(wav_path),
                "label": label,
                "split": split,
                "language": "ar",
                "speaker": row["client_id"],
                "source": "common-voice-arabic",
                "source_path": row["path"],
                "sentence": row["sentence"],
                "licence": "CC0-1.0",
            }
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/voiceshield-adapt"))
    parser.add_argument("--out-manifest", type=Path, default=ROOT / "benchmarks" / "manifests" / "dubai_sets.json")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    work = args.work_dir
    cv_dir = work / "cv"
    train_rows = load_cv([cv_dir / "train.parquet", cv_dir / "train2.parquet"])
    val_rows = load_cv([cv_dir / "validation.parquet"])
    test_rows = load_cv([cv_dir / "test.parquet"])
    train_spk = {r["client_id"] for r in train_rows}
    val_spk = {r["client_id"] for r in val_rows}
    test_spk = {r["client_id"] for r in test_rows}
    overlap = {
        "train_val": len(train_spk & val_spk),
        "train_test": len(train_spk & test_spk),
        "val_test": len(val_spk & test_spk),
    }
    if any(overlap.values()):
        raise SystemExit(f"Common Voice speaker overlap: {overlap}")

    sets_dir = work / "sets"
    arabic_train_b = pick_bonafide(train_rows, 240, max_per_speaker=16, seed=SEED)
    arabic_cal_b = pick_bonafide(val_rows, 80, max_per_speaker=4, seed=SEED + 1)
    arabic_test_b = pick_bonafide(test_rows, 200, max_per_speaker=2, seed=SEED + 2)

    used_sentences = {r["sentence"] for r in arabic_train_b + arabic_cal_b + arabic_test_b}
    train_piper_txt = pick_sentences(train_rows, 120, SEED + 3, used_sentences)
    used_sentences |= {r["sentence"] for r in train_piper_txt}
    train_mms_txt = pick_sentences(train_rows, 80, SEED + 4, used_sentences)
    cal_piper_txt = pick_sentences(val_rows, 40, SEED + 5, set())
    cal_mms_txt = pick_sentences(val_rows, 40, SEED + 6, {r["sentence"] for r in cal_piper_txt})
    test_piper_txt = pick_sentences(test_rows, 100, SEED + 7, set())
    test_mms_txt = pick_sentences(test_rows, 100, SEED + 8, {r["sentence"] for r in test_piper_txt})

    manifest: dict = {
        "seed": SEED,
        "speaker_overlap_common_voice": overlap,
        "common_voice_speakers": {
            "train": len(train_spk),
            "validation": len(val_spk),
            "test": len(test_spk),
        },
        "clips": [],
    }

    manifest["clips"].extend(materialize_cv(arabic_train_b, sets_dir, "ar_train_bona", 0, "train"))
    manifest["clips"].extend(materialize_cv(arabic_cal_b, sets_dir, "ar_cal_bona", 0, "calibration"))
    manifest["clips"].extend(materialize_cv(arabic_test_b, sets_dir, "ar_test_bona", 0, "test"))

    from piper import PiperVoice

    voice = PiperVoice.load(str(Path("/tmp/voiceshield-models/piper/ar_JO-clartts-medium.onnx")))

    def add_piper(rows: list[dict], split: str, prefix: str) -> None:
        for i, row in enumerate(rows):
            clip_id = f"{prefix}_{i:04d}"
            wav_path = sets_dir / split / f"{clip_id}.wav"
            if not wav_path.is_file():
                synth_piper(voice, row["sentence"], wav_path)
            manifest["clips"].append(
                {
                    "id": clip_id,
                    "path": str(wav_path),
                    "label": 1,
                    "split": split,
                    "language": "ar",
                    "speaker": "piper-ar_JO-clartts",
                    "source": "piper-ar_JO-clartts-medium",
                    "source_path": row["path"],
                    "sentence": row["sentence"],
                    "licence": "CC-BY-4.0",
                }
            )
            if (i + 1) % 20 == 0:
                print(f"piper {split} {i+1}/{len(rows)}", flush=True)

    add_piper(train_piper_txt, "train", "ar_train_piper")
    add_piper(cal_piper_txt, "calibration", "ar_cal_piper")
    add_piper(test_piper_txt, "test", "ar_test_piper")

    import torch
    from transformers import AutoTokenizer, VitsModel

    torch.set_num_threads(1)
    mms = VitsModel.from_pretrained("/tmp/voiceshield-models/mms-tts-ara")
    mms_tok = AutoTokenizer.from_pretrained("/tmp/voiceshield-models/mms-tts-ara")
    mms.eval()

    def add_mms(rows: list[dict], split: str, prefix: str) -> None:
        for i, row in enumerate(rows):
            clip_id = f"{prefix}_{i:04d}"
            wav_path = sets_dir / split / f"{clip_id}.wav"
            if not wav_path.is_file():
                synth_mms(mms, mms_tok, row["sentence"], wav_path)
            manifest["clips"].append(
                {
                    "id": clip_id,
                    "path": str(wav_path),
                    "label": 1,
                    "split": split,
                    "language": "ar",
                    "speaker": "mms-tts-ara",
                    "source": "facebook/mms-tts-ara",
                    "source_path": row["path"],
                    "sentence": row["sentence"],
                    "licence": "CC-BY-NC-4.0",
                }
            )
            if (i + 1) % 10 == 0:
                print(f"mms {split} {i+1}/{len(rows)}", flush=True)

    add_mms(train_mms_txt, "train", "ar_train_mms")
    add_mms(cal_mms_txt, "calibration", "ar_cal_mms")
    add_mms(test_mms_txt, "test", "ar_test_mms")

    # FLEURS extra bona fide. No speaker ids are published.
    fleurs_root = work / "fleurs"
    for split_name, dest_split, n, seed in (
        ("train", "train", 160, SEED + 9),
        ("dev", "calibration", 40, SEED + 10),
        ("test", "fleurs_test", 80, SEED + 11),
    ):
        rows = list(csv.reader((fleurs_root / f"{split_name}.tsv").open(), delimiter="\t"))
        rng = np.random.default_rng(seed)
        picks = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
        for j, idx in enumerate(picks):
            row = rows[int(idx)]
            src = fleurs_root / "audio" / split_name / row[1]
            clip_id = f"fleurs_{split_name}_{j:04d}"
            wav_path = sets_dir / dest_split / f"{clip_id}.wav"
            if not wav_path.is_file():
                wav, sr = sf.read(src, dtype="float32")
                write_wav(wav_path, resample_mono(wav, sr, 16_000))
            manifest["clips"].append(
                {
                    "id": clip_id,
                    "path": str(wav_path),
                    "label": 0,
                    "split": dest_split,
                    "language": "ar",
                    "speaker": "fleurs-unpublished",
                    "source": "google/fleurs-ar_eg",
                    "source_path": row[1],
                    "sentence": row[2],
                    "licence": "CC-BY-4.0",
                }
            )

    # ASVspoof 2019 LA train, speaker-disjoint train vs calibration.
    table = pq.read_table(work / "asvtrain" / "train.parquet")
    speakers = sorted(set(table.column("speaker_id").to_pylist()))
    rng = np.random.default_rng(SEED + 12)
    rng.shuffle(speakers)
    cal_speakers = set(speakers[:4])
    train_speakers = set(speakers[4:])
    buckets = {"train": {"0": [], "1": []}, "calibration": {"0": [], "1": []}}
    for i in range(table.num_rows):
        speaker = table.column("speaker_id")[i].as_py()
        label = int(table.column("key")[i].as_py())
        split = "calibration" if speaker in cal_speakers else "train"
        if speaker not in train_speakers and speaker not in cal_speakers:
            continue
        buckets[split][str(label)].append(i)
    quotas = {"train": {0: 400, 1: 400}, "calibration": {0: 120, 1: 120}}
    for split, by_label in buckets.items():
        for label, indices in by_label.items():
            label_i = int(label)
            need = quotas[split][label_i]
            if len(indices) < need:
                raise SystemExit(f"ASVspoof {split} label {label} has {len(indices)} < {need}")
            pick = rng.choice(len(indices), size=need, replace=False)
            for j, local in enumerate(pick):
                row_i = indices[int(local)]
                clip_id = f"asv_{split}_{label_i}_{j:04d}"
                wav_path = sets_dir / split / f"{clip_id}.wav"
                if not wav_path.is_file():
                    blob = table.column("audio")[row_i].as_py()["bytes"]
                    audio, _ = decode_audio(blob)
                    write_wav(wav_path, audio)
                manifest["clips"].append(
                    {
                        "id": clip_id,
                        "path": str(wav_path),
                        "label": label_i,
                        "split": split,
                        "language": "en",
                        "speaker": table.column("speaker_id")[row_i].as_py(),
                        "source": "ASVspoof2019_LA_train",
                        "source_path": table.column("audio_file_name")[row_i].as_py(),
                        "system_id": table.column("system_id")[row_i].as_py(),
                        "licence": "ASVspoof 2019 research corpus; mirror licence undeclared",
                    }
                )

    manifest["asvspoof_train_speakers"] = sorted(train_speakers)
    manifest["asvspoof_calibration_speakers"] = sorted(cal_speakers)
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    # Drop raw audio bytes; manifests store paths and metadata only.
    args.out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    counts: dict[str, int] = {}
    for clip in manifest["clips"]:
        key = f"{clip['split']}:{clip['language']}:{clip['label']}:{clip['source']}"
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({"n": len(manifest["clips"]), "counts": counts, "overlap": overlap}, indent=2))


if __name__ == "__main__":
    main()
