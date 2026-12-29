"""Frozen model identity and decision thresholds.

Thresholds are filled from the held-out calibration split in
benchmarks/results/calibration.json. Do not edit them by hand without
re-running the calibration script.
"""

MODEL_ID = "Tamarillo/voice-deepfake-guard-small-en"
MODEL_REVISION = "97caf940337b93f81dbcbf7370cc14b7c6141593"
MODEL_FILE = "onnx/model_fp16.onnx"
MODEL_SOURCE = "https://huggingface.co/Tamarillo/voice-deepfake-guard-small-en"
MODEL_LICENSE = "Apache-2.0"
MODEL_PARAMS = 94_568_207
TARGET_SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 64_000  # 4.0 s, model-card max clip length
HOP_SAMPLES = 32_000  # 2.0 s
MIN_SAMPLES = 16_000  # 1.0 s floor before scoring
MAX_DURATION_SEC = 60.0
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

# Chosen on a held-out calibration split (seed 11, 250+250 clips per dataset).
# Step-up 0.35 kept bonafide false positives near 1–2% while catching most
# In-the-Wild spoofs. Block 0.70 is the higher-confidence escalate cut.
# Risk score is round(spoof_probability * 100), so these cuts are 35 and 70.
STEP_UP_THRESHOLD = 0.35
BLOCK_THRESHOLD = 0.70
AGGREGATION = "max"
