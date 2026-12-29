export const MODEL_ID = "Tamarillo/voice-deepfake-guard-small-en";
export const MODEL_REVISION = "97caf940337b93f81dbcbf7370cc14b7c6141593";
export const MODEL_FILE = "models/voice-deepfake-guard-small-en.fp16.onnx";
export const TARGET_SAMPLE_RATE = 16_000;
export const WINDOW_SAMPLES = 64_000;
export const HOP_SAMPLES = 32_000;
export const MIN_SAMPLES = 16_000;
export const MAX_DURATION_SEC = 60;

// Kept in sync with server/voiceshield_infer/constants.py after calibration.
export const STEP_UP_THRESHOLD = 0.35;
export const BLOCK_THRESHOLD = 0.7;
export const AGGREGATION: "mean" | "max" = "max";

export const MODEL_ASSET_URLS = [
  `/__cursor/assets/${MODEL_FILE}`,
  `/models/${MODEL_FILE.split("/").pop()}`,
];
