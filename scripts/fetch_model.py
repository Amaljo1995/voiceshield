#!/usr/bin/env python3
"""Download the pinned VoiceShield ONNX checkpoint. No credentials required."""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "97caf940337b93f81dbcbf7370cc14b7c6141593"
URL = (
    "https://huggingface.co/Tamarillo/voice-deepfake-guard-small-en/resolve/"
    f"{REVISION}/onnx/model_fp16.onnx"
)
DEST = ROOT / "models" / "voice-deepfake-guard-small-en.fp16.onnx"
ASSET = ROOT / "public" / "__cursor" / "assets" / "models" / "voice-deepfake-guard-small-en.fp16.onnx"
# Filled after the first verified download. Empty means "record on fetch".
EXPECTED_SHA256 = "c8639f5d54f49a32676626fe99de10867740457ccf409457e5e355e644e03b62"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out)
    tmp.replace(dest)


def main() -> int:
    if not DEST.is_file():
        local = Path("/tmp/voiceshield-models/tamarillo-small/model_fp16.onnx")
        if local.is_file():
            DEST.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, DEST)
        else:
            download(URL, DEST)
    digest = sha256(DEST)
    print(f"{DEST} sha256={digest} bytes={DEST.stat().st_size}")
    if EXPECTED_SHA256 and digest != EXPECTED_SHA256:
        print("checksum mismatch", file=sys.stderr)
        return 1
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    if not ASSET.is_file() or sha256(ASSET) != digest:
        shutil.copy2(DEST, ASSET)
    print(f"asset {ASSET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
