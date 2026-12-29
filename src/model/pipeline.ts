import {
  AGGREGATION,
  BLOCK_THRESHOLD,
  HOP_SAMPLES,
  MIN_SAMPLES,
  STEP_UP_THRESHOLD,
  TARGET_SAMPLE_RATE,
  WINDOW_SAMPLES,
} from "./constants";
import type { GateVerdict } from "../dsp/types";

export interface WindowScore {
  start_sec: number;
  end_sec: number;
  spoof_probability: number;
}

export function gateForProbability(
  spoofProbability: number,
  stepUp = STEP_UP_THRESHOLD,
  block = BLOCK_THRESHOLD,
): GateVerdict {
  if (spoofProbability >= block) return "BLOCK & ESCALATE";
  if (spoofProbability >= stepUp) return "STEP-UP CHALLENGE";
  return "ALLOW";
}

export function riskFromProbability(spoofProbability: number): number {
  const clipped = Math.min(1, Math.max(0, spoofProbability));
  return Math.round(clipped * 100);
}

export function resampleLinear(samples: Float32Array, sampleRate: number, targetRate = TARGET_SAMPLE_RATE): Float32Array {
  if (sampleRate === targetRate) return samples;
  if (sampleRate <= 0) throw new Error("sample_rate must be positive");
  const outLength = Math.max(1, Math.round((samples.length * targetRate) / sampleRate));
  const out = new Float32Array(outLength);
  const ratio = (samples.length - 1) / Math.max(1, outLength - 1);
  for (let i = 0; i < outLength; i++) {
    const src = i * ratio;
    const left = Math.floor(src);
    const right = Math.min(samples.length - 1, left + 1);
    const frac = src - left;
    out[i] = samples[left] * (1 - frac) + samples[right] * frac;
  }
  return out;
}

export function slidingWindows(
  samples: Float32Array,
  window = WINDOW_SAMPLES,
  hop = HOP_SAMPLES,
): Array<{ start: number; chunk: Float32Array }> {
  let audio = samples;
  if (audio.length < MIN_SAMPLES) {
    const padded = new Float32Array(MIN_SAMPLES);
    padded.set(audio);
    audio = padded;
  }
  if (audio.length <= window) return [{ start: 0, chunk: audio }];
  const starts: number[] = [];
  for (let start = 0; start + window <= audio.length; start += hop) starts.push(start);
  const last = audio.length - window;
  if (starts[starts.length - 1] !== last) starts.push(last);
  return starts.map((start) => ({ start, chunk: audio.subarray(start, start + window) }));
}

export function normalizeWindow(window: Float32Array): Float32Array {
  let sum = 0;
  for (let i = 0; i < window.length; i++) sum += window[i];
  const mean = sum / window.length;
  let varSum = 0;
  for (let i = 0; i < window.length; i++) {
    const d = window[i] - mean;
    varSum += d * d;
  }
  const variance = varSum / window.length;
  const scale = 1 / Math.sqrt(variance + 1e-7);
  const out = new Float32Array(window.length);
  for (let i = 0; i < window.length; i++) out[i] = (window[i] - mean) * scale;
  return out;
}

export function softmaxSpoof(logits: ArrayLike<number>): number {
  const a = logits[0];
  const b = logits[1];
  const max = Math.max(a, b);
  const ea = Math.exp(a - max);
  const eb = Math.exp(b - max);
  return ea / (ea + eb);
}

export function aggregateProbabilities(probabilities: number[], method: "mean" | "max" = AGGREGATION): number {
  if (!probabilities.length) throw new Error("no window scores to aggregate");
  if (method === "max") return Math.max(...probabilities);
  return probabilities.reduce((sum, value) => sum + value, 0) / probabilities.length;
}

export function windowBounds(start: number, chunkLength: number, total: number): { start_sec: number; end_sec: number } {
  const end = Math.min(total, start + chunkLength);
  return {
    start_sec: Math.round((start / TARGET_SAMPLE_RATE) * 1000) / 1000,
    end_sec: Math.round((end / TARGET_SAMPLE_RATE) * 1000) / 1000,
  };
}
