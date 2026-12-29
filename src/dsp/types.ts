export type GateVerdict = "ALLOW" | "STEP-UP CHALLENGE" | "BLOCK & ESCALATE";

export interface SignalScore {
  id: "hf-vocoder" | "pitch-jitter" | "silence-gating" | "temporal-coherence";
  score: number;
  summary: string;
  metrics: Record<string, number>;
}

export interface SpectrogramFrame {
  magnitudes: Float32Array;
}

export interface WindowScore {
  start_sec: number;
  end_sec: number;
  spoof_probability: number;
}

export interface AnalysisResult {
  sampleRate: number;
  durationSec: number;
  frameCount: number;
  hopSec: number;
  riskScore: number;
  confidence: number;
  confidenceInterval: [number, number];
  gate: GateVerdict;
  signals: SignalScore[];
  waveformPeaks: Float32Array;
  spectrogram: Float32Array[];
  spectrogramFmax: number;
  pitchTrack: Float32Array;
  analysisMs: number;
  featureVector: Record<string, number>;
  modelId?: string;
  modelRuntime?: string;
  spoofProbability?: number;
  windows?: WindowScore[];
  aggregation?: string;
  dspRiskScore?: number;
}

export function gateForScore(score: number): GateVerdict {
  if (score >= 70) return "BLOCK & ESCALATE";
  if (score >= 35) return "STEP-UP CHALLENGE";
  return "ALLOW";
}

export function clamp(value: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, value));
}

export function lerpScore(value: number, x0: number, x1: number, y0: number, y1: number): number {
  if (x1 === x0) return y0;
  const t = clamp((value - x0) / (x1 - x0), 0, 1);
  return y0 + t * (y1 - y0);
}
