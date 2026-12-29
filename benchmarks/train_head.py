#!/usr/bin/env python3
"""Train a light anti-spoof head on frozen HuBERT layer means.

No GPU is used. The backbone stays frozen. Cached features are the
time-mean of each HuBERT hidden layer. The trained parameters are the
weighted layer sum, projector, and classifier of
Tamarillo/voice-deepfake-guard-small-en.

Telephony copies of training clips are included. Calibration clips are
not used for gradient updates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from voiceshield_infer.telephony import augment_telephony  # noqa: E402

CKPT = Path("/tmp/voiceshield-models/small-pt")


class Head(nn.Module):
    def __init__(self, layer_weights: torch.Tensor, projector: nn.Module, classifier: nn.Module) -> None:
        super().__init__()
        self.layer_weights = nn.Parameter(layer_weights.detach().clone())
        self.projector = projector
        self.classifier = classifier

    def forward(self, layer_means: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.layer_weights, dim=0)
        pooled = torch.sum(layer_means * weights[None, :, None], dim=1)
        return self.classifier(self.projector(pooled))


def load_model():
    from transformers import HubertForSequenceClassification

    model = HubertForSequenceClassification.from_pretrained(str(CKPT), attn_implementation="eager")
    model.eval()
    return model


def layer_means(model, samples: np.ndarray) -> np.ndarray:
    wav = np.asarray(samples, dtype=np.float32)
    if wav.shape[0] > 64_000:
        wav = wav[:64_000]
    if wav.shape[0] < 16_000:
        wav = np.pad(wav, (0, 16_000 - wav.shape[0]))
    wav = (wav - wav.mean()) / (wav.std() + 1e-7)
    tensor = torch.from_numpy(wav)[None, :]
    with torch.inference_mode():
        hidden = model.hubert(tensor, output_hidden_states=True).hidden_states
        stacked = torch.stack([h.mean(dim=1) for h in hidden], dim=1)
    return stacked.squeeze(0).cpu().numpy().astype(np.float32)


def read_wav(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if sr != 16_000:
        raise SystemExit(f"{path} sample rate {sr}")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks" / "manifests" / "dubai_sets.json")
    parser.add_argument("--cache", type=Path, default=Path("/tmp/voiceshield-adapt/feature_cache.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/voiceshield-models/dubai-head"))
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    torch.manual_seed(20261229)

    manifest = json.loads(args.manifest.read_text())
    train = [c for c in manifest["clips"] if c["split"] == "train"]
    model = load_model()

    if args.cache.is_file():
        cached = np.load(args.cache, allow_pickle=True)
        features = cached["features"]
        labels = cached["labels"]
        ids = cached["ids"].tolist()
    else:
        feats = []
        labels = []
        ids = []
        rng = np.random.default_rng(20261229)
        for i, clip in enumerate(train):
            wav = read_wav(clip["path"])
            feats.append(layer_means(model, wav))
            # Hubert labels: 0 fake, 1 real. Manifest label 1 is spoof.
            labels.append(0 if clip["label"] == 1 else 1)
            ids.append(clip["id"] + ":clean")
            tel = augment_telephony(wav, 16_000, rng)
            feats.append(layer_means(model, tel))
            labels.append(0 if clip["label"] == 1 else 1)
            ids.append(clip["id"] + ":tel")
            if (i + 1) % 25 == 0:
                print(f"features {i+1}/{len(train)}", flush=True)
        features = np.stack(feats)
        labels = np.asarray(labels, dtype=np.int64)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.cache, features=features, labels=labels, ids=np.asarray(ids))

    head = Head(model.layer_weights.data, model.projector, model.classifier)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    x = torch.from_numpy(features)
    y = torch.from_numpy(labels)
    # Class balance.
    counts = torch.bincount(y, minlength=2).float()
    weights = counts.sum() / (2.0 * counts.clamp_min(1.0))
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    history = []
    for epoch in range(args.epochs):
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "layer_weights": head.layer_weights.detach().cpu(),
            "projector": head.projector.state_dict(),
            "classifier": head.classifier.state_dict(),
            "history": history,
            "n_train_views": int(x.shape[0]),
        },
        args.out_dir / "head.pt",
    )
    (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2))
    print("saved", args.out_dir / "head.pt")


if __name__ == "__main__":
    main()
