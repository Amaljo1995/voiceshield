#!/usr/bin/env python3
"""Install the shipped VoiceShield FP16 ONNX weights into models/ and the app assets folder.

The adapted checkpoint is produced locally by benchmarks/train_head.py,
benchmarks/select_interpolation.py, and benchmarks/export_adapted_onnx.py.
It is not hosted on Hugging Face. This script copies a verified local file.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "b12b5a94183158dbe4b96660b0912d46f8a18791965dbd63cfb37a7715b610b1"
CANDIDATES = [
    ROOT / "models" / "voiceshield-dubai.fp16.onnx",
    Path("/tmp/voiceshield-models/dubai-interp/voiceshield-dubai.fp16.onnx"),
]
DEST = ROOT / "models" / "voiceshield-dubai.fp16.onnx"
ASSET = ROOT / "public" / "__cursor" / "assets" / "models" / "voiceshield-dubai.fp16.onnx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    source = next((path for path in CANDIDATES if path.is_file()), None)
    if source is None:
        raise SystemExit(
            "voiceshield-dubai.fp16.onnx not found. Rebuild it with the scripts in benchmarks/."
        )
    digest = sha256(source)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"unexpected model sha256 {digest}")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != DEST.resolve():
        shutil.copy2(source, DEST)
    shutil.copy2(DEST, ASSET)
    print(f"installed {DEST} sha256={digest}")


if __name__ == "__main__":
    main()
    sys.exit(0)
