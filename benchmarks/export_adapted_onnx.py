#!/usr/bin/env python3
"""Write the adapted HuBERT checkpoint and export a float ONNX model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import HubertForSequenceClassification


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/voiceshield-models/dubai-head"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = HubertForSequenceClassification.from_pretrained(
        "/tmp/voiceshield-models/small-pt", attn_implementation="eager"
    )
    payload = torch.load(args.head, map_location="cpu", weights_only=False)
    model.layer_weights.data.copy_(payload["layer_weights"])
    model.projector.load_state_dict(payload["projector"])
    model.classifier.load_state_dict(payload["classifier"])
    model.eval()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir / "hf")
    dummy = torch.zeros(1, 64_000, dtype=torch.float32)
    onnx_path = args.out_dir / "voiceshield-dubai.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input_values"],
        output_names=["logits"],
        dynamic_axes={"input_values": {0: "batch", 1: "samples"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print("exported", onnx_path, "bytes", onnx_path.stat().st_size)

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    wav = np.random.default_rng(0).normal(0, 0.1, size=(1, 32_000)).astype(np.float32)
    wav = (wav - wav.mean()) / (wav.std() + 1e-7)
    onnx_logits = session.run(None, {"input_values": wav})[0]
    with torch.inference_mode():
        torch_logits = model(torch.from_numpy(wav)).logits.numpy()
    delta = float(np.max(np.abs(onnx_logits - torch_logits)))
    print("max_logit_delta", delta)
    if delta > 1e-3:
        raise SystemExit("ONNX export diverged from PyTorch")


if __name__ == "__main__":
    main()
