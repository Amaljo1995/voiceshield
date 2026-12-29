#!/usr/bin/env python3
"""Leave-one-generator-out Arabic evaluation.

For each held-out Arabic spoof family, this script:
1. Trains the light head on the cached training features, excluding that family.
2. Chooses the interpolation alpha on calibration clips that also exclude that family.
3. Scores the held-out family and the same Arabic bona fide test clips.

Shipped gates 0.83 and 0.93 are not retuned. Test clips are not used for
training or alpha selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from eval_dubai import eer_auc, load_manifest_clips, score_clips, summarize  # noqa: E402
from export_adapted_onnx import main as export_main  # noqa: E402
from select_interpolation import ALPHAS, load_interpolated, spoof_prob  # noqa: E402
from train_head import Head, load_model  # noqa: E402

TRAIN_CACHE = Path("/tmp/voiceshield-adapt/feature_cache.npz")
CAL_CACHE = Path("/tmp/voiceshield-adapt/calibration_features.npz")
STEP_UP = 0.83
BLOCK = 0.93

FAMILIES = {
    "piper": {
        "train_prefix": "ar_train_piper_",
        "cal_source": "piper-ar_JO-clartts-medium",
        "test_source": "piper-ar_JO-clartts-medium",
    },
    "mms": {
        "train_prefix": "ar_train_mms_",
        "cal_source": "facebook/mms-tts-ara",
        "test_source": "facebook/mms-tts-ara",
    },
}


def train_head(features: np.ndarray, labels: np.ndarray, epochs: int = 40) -> dict:
    torch.manual_seed(20261229)
    model = load_model()
    head = Head(model.layer_weights.data, model.projector, model.classifier)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    x = torch.from_numpy(features)
    y = torch.from_numpy(labels)
    counts = torch.bincount(y, minlength=2).float()
    weights = counts.sum() / (2.0 * counts.clamp_min(1.0))
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    history = []
    for epoch in range(epochs):
        head.train()
        perm = torch.randperm(x.shape[0])
        total = 0.0
        n = 0
        for start in range(0, x.shape[0], 64):
            idx = perm[start : start + 64]
            opt.zero_grad()
            logits = head(x[idx])
            loss = loss_fn(logits, y[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * idx.shape[0]
            n += idx.shape[0]
        history.append({"epoch": epoch + 1, "loss": total / max(n, 1)})
        print(f"epoch {epoch+1} loss {history[-1]['loss']:.4f}", flush=True)
    return {
        "layer_weights": head.layer_weights.detach().cpu(),
        "projector": head.projector.state_dict(),
        "classifier": head.classifier.state_dict(),
        "history": history,
        "n_train_views": int(x.shape[0]),
    }


def select_alpha(adapted: dict, cal: dict, held_source: str) -> dict:
    features = cal["features"]
    labels = cal["labels"]
    groups = cal["groups"].tolist()
    sources = cal["sources"].tolist()
    keep = np.asarray([src != held_source for src in sources])
    features = features[keep]
    labels = labels[keep]
    groups = [g for g, flag in zip(groups, keep.tolist()) if flag]
    report = {
        "held_out_calibration_source": held_source,
        "n_calibration_views": int(len(labels)),
        "selection_rule": "lowest mean calibration EER across language and channel groups, held-out generator excluded",
        "alphas": [],
    }
    best = None
    for alpha in ALPHAS:
        model = load_interpolated(alpha, adapted)
        scores = np.asarray([spoof_prob(model, feat) for feat in features], dtype=np.float64)
        group_eers = {}
        for group in sorted(set(groups)):
            mask = np.asarray([g == group for g in groups])
            if len(set(labels[mask].tolist())) < 2:
                continue
            _, eer, _ = eer_auc(scores[mask], labels[mask])
            group_eers[group] = eer
        mean_eer = float(np.mean(list(group_eers.values())))
        row = {"alpha": alpha, "mean_eer": mean_eer, "group_eer": group_eers}
        report["alphas"].append(row)
        print(json.dumps(row), flush=True)
        if best is None or mean_eer < best["mean_eer"]:
            best = row
    report["chosen_alpha"] = best["alpha"]
    report["chosen_mean_eer"] = best["mean_eer"]
    return report


def export_onnx(head_path: Path, out_dir: Path) -> Path:
    sys.argv = ["export_adapted_onnx.py", "--head", str(head_path), "--out-dir", str(out_dir)]
    export_main()
    return out_dir / "voiceshield-dubai.onnx"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=sorted(FAMILIES), required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    family = FAMILIES[args.family]
    if not TRAIN_CACHE.is_file() or not CAL_CACHE.is_file():
        raise SystemExit("feature caches missing")

    train = np.load(TRAIN_CACHE, allow_pickle=True)
    ids = train["ids"].tolist()
    keep = np.asarray([not item.startswith(family["train_prefix"]) for item in ids])
    print(f"train views kept {int(keep.sum())}/{len(ids)} held out {args.family}", flush=True)
    adapted = train_head(train["features"][keep], train["labels"][keep])

    work = Path(f"/tmp/voiceshield-models/logo-{args.family}")
    work.mkdir(parents=True, exist_ok=True)
    torch.save(adapted, work / "head.pt")

    cal = np.load(CAL_CACHE, allow_pickle=True)
    selection = select_alpha(adapted, cal, family["cal_source"])
    (work / "interpolation_selection.json").write_text(json.dumps(selection, indent=2))
    alpha = float(selection["chosen_alpha"])
    interpolated = load_interpolated(alpha, adapted)
    head_path = work / "interpolated_head.pt"
    torch.save(
        {
            "alpha": alpha,
            "layer_weights": interpolated.layer_weights.detach().cpu(),
            "projector": interpolated.projector.state_dict(),
            "classifier": interpolated.classifier.state_dict(),
        },
        head_path,
    )
    onnx_path = export_onnx(head_path, work)

    manifest = json.loads((ROOT / "benchmarks" / "manifests" / "dubai_sets.json").read_text())
    bona = []
    spoof = []
    for clip in manifest["clips"]:
        if clip["split"] != "test" or clip["language"] != "ar":
            continue
        if clip["label"] == 0:
            bona.append(clip)
        elif clip["source"] == family["test_source"]:
            spoof.append(clip)
    clips = []
    import soundfile as sf

    for clip in bona + spoof:
        wav, sr = sf.read(clip["path"], dtype="float32")
        clips.append((clip["id"], int(clip["label"]), np.asarray(wav, dtype=np.float32), int(sr)))
    print(f"scoring {len(clips)} clips clean and telephony", flush=True)
    clean = score_clips(None, clips, telephony=False, workers=args.workers, model_path=onnx_path)
    tel = score_clips(None, clips, telephony=True, workers=args.workers, model_path=onnx_path)
    report = {
        "protocol": "leave-one-generator-out",
        "held_out_family": args.family,
        "held_out_source": family["test_source"],
        "train_views": adapted["n_train_views"],
        "chosen_alpha": alpha,
        "gates_retuned": False,
        "step_up": STEP_UP,
        "block": BLOCK,
        "onnx": str(onnx_path),
        "interpolation": selection,
        "clean": summarize(clean["scores"], clean["labels"], STEP_UP, BLOCK, clean["latencies"]),
        "telephony": summarize(tel["scores"], tel["labels"], STEP_UP, BLOCK, tel["latencies"]),
        "clean_ids": clean["ids"],
        "telephony_ids": tel["ids"],
    }
    # Keep raw scores, drop nothing the summary already stores.
    out = ROOT / "benchmarks" / "results" / f"logo_{args.family}.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out, "clean eer", report["clean"]["eer"], "tel eer", report["telephony"]["eer"], flush=True)


if __name__ == "__main__":
    main()
