#!/usr/bin/env python3
"""Choose a head interpolation weight on calibration data only.

The adapted head improved Arabic and ASVspoof but regressed In-the-Wild.
This script interpolates the original and adapted heads:

    adapted_weight * alpha + original_weight * (1 - alpha)

Alpha is chosen by mean EER on calibration clips. Test clips are not read.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import HubertForSequenceClassification

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from eval_dubai import eer_auc  # noqa: E402
from train_head import layer_means, read_wav  # noqa: E402
from voiceshield_infer.telephony import eval_telephony  # noqa: E402

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def spoof_prob(model, layer_mean: np.ndarray) -> float:
    tensor = torch.from_numpy(layer_mean)[None, :, :]
    with torch.inference_mode():
        weights = torch.softmax(model.layer_weights, dim=0)
        pooled = torch.sum(tensor * weights[None, :, None], dim=1)
        logits = model.classifier(model.projector(pooled))[0]
        prob = torch.softmax(logits, dim=-1)[0]
    return float(prob.item())


def load_interpolated(alpha: float, adapted: dict):
    model = HubertForSequenceClassification.from_pretrained(
        "/tmp/voiceshield-models/small-pt", attn_implementation="eager"
    )
    orig_layer = model.layer_weights.detach().clone()
    orig_proj = {k: v.detach().clone() for k, v in model.projector.state_dict().items()}
    orig_cls = {k: v.detach().clone() for k, v in model.classifier.state_dict().items()}
    model.layer_weights.data.copy_(alpha * adapted["layer_weights"] + (1.0 - alpha) * orig_layer)
    model.projector.load_state_dict(
        {k: alpha * adapted["projector"][k] + (1.0 - alpha) * orig_proj[k] for k in orig_proj}
    )
    model.classifier.load_state_dict(
        {k: alpha * adapted["classifier"][k] + (1.0 - alpha) * orig_cls[k] for k in orig_cls}
    )
    model.eval()
    return model


def itw_calibration(n_each: int = 100) -> list[dict]:
    prev = json.loads((ROOT / "benchmarks" / "results" / "benchmark_results.json").read_text())
    blocked = set(prev["datasets"]["InTheWild"]["test"]["paths"])
    cal_ids = json.loads((ROOT / "benchmarks" / "results" / "calibration_ids.json").read_text())
    for item in cal_ids["InTheWild"]:
        blocked.add(str(item[2]))
    rows = []
    for shard in sorted(Path("/tmp/voiceshield-data/itw").glob("test-*.parquet")):
        table = pq.read_table(shard, columns=["path", "label", "notes"])
        for i, (path, label, notes) in enumerate(
            zip(table.column("path").to_pylist(), table.column("label").to_pylist(), table.column("notes").to_pylist())
        ):
            if str(path) in blocked:
                continue
            speaker = json.loads(notes).get("speaker", "")
            rows.append((str(shard), i, str(path), int(label), speaker))
    rng = np.random.default_rng(20261229)
    chosen = []
    for label in (0, 1):
        pool = [row for row in rows if row[3] == label]
        picks = rng.choice(len(pool), size=n_each, replace=False)
        chosen.extend(pool[int(i)] for i in picks)
    clips = []
    cache = {}
    out_dir = Path("/tmp/voiceshield-adapt/sets/itw_calibration")
    out_dir.mkdir(parents=True, exist_ok=True)
    for shard, row_i, path, label, speaker in chosen:
        dest = out_dir / path
        if not dest.is_file():
            if shard not in cache:
                cache[shard] = pq.read_table(shard, columns=["audio"]).column("audio")
            wav, sr = sf.read(io.BytesIO(cache[shard][row_i].as_py()["bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            sf.write(dest, wav, sr)
        clips.append(
            {
                "id": f"itw_cal_{path}",
                "path": str(dest),
                "label": label,
                "split": "calibration_itw",
                "language": "en",
                "speaker": speaker,
                "source": "InTheWild",
            }
        )
    return clips


def main() -> None:
    torch.set_num_threads(1)
    manifest = json.loads((ROOT / "benchmarks" / "manifests" / "dubai_sets.json").read_text())
    clips = [c for c in manifest["clips"] if c["split"] == "calibration"]
    clips.extend(itw_calibration())
    backbone = HubertForSequenceClassification.from_pretrained(
        "/tmp/voiceshield-models/small-pt", attn_implementation="eager"
    )
    backbone.eval()
    feats = []
    labels = []
    groups = []
    for i, clip in enumerate(clips):
        wav = read_wav(clip["path"]) if clip["path"].endswith(".wav") else None
        if wav is None:
            audio, sr = sf.read(clip["path"], dtype="float32")
            wav = audio
        for telephony, suffix in ((False, "clean"), (True, "tel")):
            audio = eval_telephony(wav, 16_000) if telephony else wav
            feats.append(layer_means(backbone, audio))
            labels.append(int(clip["label"]))
            groups.append(f"{clip['language']}:{clip['source']}:{suffix}")
        if (i + 1) % 25 == 0:
            print(f"cal features {i+1}/{len(clips)}", flush=True)
    features = np.stack(feats)
    labels_a = np.asarray(labels)
    # EER needs both classes. Group by language and channel, not by source,
    # because Arabic bona fide and spoof clips come from different sources.
    groups = [f"{clip_group.split(':')[0]}:{clip_group.split(':')[-1]}" for clip_group in groups]
    adapted = torch.load("/tmp/voiceshield-models/dubai-head/head.pt", map_location="cpu", weights_only=False)

    report = {"alphas": [], "selection_rule": "lowest mean calibration EER across language and channel groups"}
    best = None
    for alpha in ALPHAS:
        model = load_interpolated(alpha, adapted)
        scores = np.asarray([spoof_prob(model, feat) for feat in features], dtype=np.float64)
        group_eers = {}
        for group in sorted(set(groups)):
            mask = np.asarray([g == group for g in groups])
            if len(set(labels_a[mask].tolist())) < 2:
                continue
            _, eer, _ = eer_auc(scores[mask], labels_a[mask])
            group_eers[group] = eer
        mean_eer = float(np.mean(list(group_eers.values())))
        row = {"alpha": alpha, "mean_eer": mean_eer, "group_eer": group_eers}
        report["alphas"].append(row)
        print(json.dumps(row), flush=True)
        if best is None or mean_eer < best["mean_eer"]:
            best = row
    report["chosen_alpha"] = best["alpha"]
    out = ROOT / "benchmarks" / "results" / "interpolation_selection.json"
    out.write_text(json.dumps(report, indent=2))
    # Save interpolated head for the chosen alpha.
    chosen = load_interpolated(best["alpha"], adapted)
    torch.save(
        {
            "alpha": best["alpha"],
            "layer_weights": chosen.layer_weights.detach().cpu(),
            "projector": chosen.projector.state_dict(),
            "classifier": chosen.classifier.state_dict(),
        },
        "/tmp/voiceshield-models/dubai-head/interpolated_head.pt",
    )
    print("chosen", best["alpha"], "mean_eer", best["mean_eer"])


if __name__ == "__main__":
    main()
