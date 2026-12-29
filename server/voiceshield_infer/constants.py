"""Shipped model identity and decision thresholds.

Thresholds come from the calibration split in
benchmarks/results/dubai_interpolated.json. Do not edit them by hand
without re-running calibration.
"""

MODEL_ID = "voiceshield-dubai-interp-a0.75"
MODEL_REVISION = "alpha-0.75-head-20261229"
MODEL_FILE = "voiceshield-dubai.fp16.onnx"
MODEL_SOURCE = "Tamarillo/voice-deepfake-guard-small-en backbone, head interpolated after Dubai adaptation"
MODEL_LICENSE = "Apache-2.0 backbone; adaptation data licences are listed in benchmarks/MODEL_CARD.md"
MODEL_PARAMS = 94_568_207
MODEL_SHA256 = "b12b5a94183158dbe4b96660b0912d46f8a18791965dbd63cfb37a7715b610b1"
TARGET_SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 64_000  # 4.0 s
HOP_SAMPLES = 32_000  # 2.0 s
MIN_SAMPLES = 16_000  # 1.0 s floor before scoring
MAX_DURATION_SEC = 60.0
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

# Chosen on the calibration split only: lowest step-up threshold with
# bona fide FPR <= 0.02 and spoof recall >= 0.60, and a block threshold
# at least 0.10 higher with FPR <= 0.01.
STEP_UP_THRESHOLD = 0.83
BLOCK_THRESHOLD = 0.93
AGGREGATION = "max"
