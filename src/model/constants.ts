export const MODEL_ID = "voiceshield-dubai-interp-a0.75";
export const MODEL_REVISION = "alpha-0.75-head-20261229";
export const MODEL_FILE = "models/voiceshield-dubai.fp16.onnx";
export const TARGET_SAMPLE_RATE = 16_000;
export const WINDOW_SAMPLES = 64_000;
export const HOP_SAMPLES = 32_000;
export const MIN_SAMPLES = 16_000;
export const MAX_DURATION_SEC = 60;

// Kept in sync with server/voiceshield_infer/constants.py after calibration.
export const STEP_UP_THRESHOLD = 0.83;
export const BLOCK_THRESHOLD = 0.93;
export const AGGREGATION: "mean" | "max" = "max";

export const MODEL_ASSET_URLS = [
  `/__cursor/assets/${MODEL_FILE}`,
  `/models/${MODEL_FILE.split("/").pop()}`,
];
