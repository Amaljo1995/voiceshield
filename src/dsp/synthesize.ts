import { mulberry32, randn } from "./rng";

export const DEMO_SAMPLE_RATE = 16000;

export type ScenarioId =
  | "genuine-human"
  | "vocoder-clone"
  | "speakerphone-replay"
  | "noisy-telephony";

export interface SynthOptions {
  sampleRate?: number;
  durationSec?: number;
  seed?: number;
  f0Base?: number;
}

interface Resonator {
  y1: number;
  y2: number;
}

const VOWELS: Array<[number, number, number]> = [
  [730, 1090, 2440],
  [270, 2290, 3010],
  [300, 870, 2240],
  [530, 1840, 2480],
  [570, 840, 2410],
  [660, 1720, 2410],
];

export function synthesizeScenario(id: ScenarioId, options: SynthOptions = {}): Float32Array {
  const sampleRate = options.sampleRate ?? DEMO_SAMPLE_RATE;
  const durationSec = options.durationSec ?? 5.4;
  const seed = options.seed ?? seedFor(id);
  const f0Base = options.f0Base ?? (id === "vocoder-clone" ? 142 : 124);

  if (id === "genuine-human") {
    return synthesizeSpeech({
      sampleRate,
      durationSec,
      seed,
      f0Base,
      jitter: 0.012,
      shimmer: 0.045,
      noiseFloor: 0.0065,
      smoothF0: false,
      digitalSilence: false,
      vocoderHf: false,
      chunkArtifacts: false,
    });
  }

  if (id === "vocoder-clone") {
    return synthesizeSpeech({
      sampleRate,
      durationSec,
      seed,
      f0Base,
      jitter: 0.00035,
      shimmer: 0.002,
      noiseFloor: 0,
      smoothF0: true,
      digitalSilence: true,
      vocoderHf: true,
      chunkArtifacts: true,
    });
  }

  if (id === "speakerphone-replay") {
    const dry = synthesizeSpeech({
      sampleRate,
      durationSec,
      seed,
      f0Base: 118,
      jitter: 0.01,
      shimmer: 0.04,
      noiseFloor: 0.005,
      smoothF0: false,
      digitalSilence: false,
      vocoderHf: false,
      chunkArtifacts: false,
    });
    return applySpeakerphone(dry, sampleRate, seed + 17);
  }

  const dry = synthesizeSpeech({
    sampleRate,
    durationSec,
    seed,
    f0Base: 128,
    jitter: 0.013,
    shimmer: 0.05,
    noiseFloor: 0.007,
    smoothF0: false,
    digitalSilence: false,
    vocoderHf: false,
    chunkArtifacts: false,
  });
  return applyTelephony(dry, sampleRate, seed + 29);
}

export function synthesizeChallengeResponse(
  kind: "human" | "clone",
  seed = 91,
): { samples: Float32Array; sampleRate: number } {
  const sampleRate = DEMO_SAMPLE_RATE;
  const samples =
    kind === "human"
      ? synthesizeSpeech({
          sampleRate,
          durationSec: 2.4,
          seed,
          f0Base: 132,
          jitter: 0.014,
          shimmer: 0.05,
          noiseFloor: 0.007,
          smoothF0: false,
          digitalSilence: false,
          vocoderHf: false,
          chunkArtifacts: false,
        })
      : synthesizeSpeech({
          sampleRate,
          durationSec: 2.4,
          seed: seed + 5,
          f0Base: 138,
          jitter: 0.0003,
          shimmer: 0.002,
          noiseFloor: 0,
          smoothF0: true,
          digitalSilence: true,
          vocoderHf: true,
          chunkArtifacts: true,
        });
  return { samples, sampleRate };
}

interface SpeechParams {
  sampleRate: number;
  durationSec: number;
  seed: number;
  f0Base: number;
  jitter: number;
  shimmer: number;
  noiseFloor: number;
  smoothF0: boolean;
  digitalSilence: boolean;
  vocoderHf: boolean;
  chunkArtifacts: boolean;
}

function synthesizeSpeech(p: SpeechParams): Float32Array {
  const rng = mulberry32(p.seed);
  const n = Math.floor(p.sampleRate * p.durationSec);
  const out = new Float32Array(n);
  const env = new Float32Array(n);
  const f0Track = new Float32Array(n);

  paintEnvelopeAndPitch(p, rng, env, f0Track);

  const r1: Resonator = { y1: 0, y2: 0 };
  const r2: Resonator = { y1: 0, y2: 0 };
  const r3: Resonator = { y1: 0, y2: 0 };
  const r4: Resonator = { y1: 0, y2: 0 };
  let phase = 0;
  let shimmerState = 1;
  let vowelIdx = 0;
  let formants = VOWELS[0];

  for (let i = 0; i < n; i++) {
    const t = i / p.sampleRate;
    if (i % Math.floor(p.sampleRate * 0.18) === 0) {
      vowelIdx = (vowelIdx + 1) % VOWELS.length;
      formants = VOWELS[vowelIdx];
    }

    const f0 = f0Track[i];
    const voiced = env[i] > 0.12 && f0 > 0;
    let source = 0;

    if (voiced) {
      const jitterMul = p.smoothF0 ? 1 : 1 + p.jitter * randn(rng);
      phase += (f0 * jitterMul) / p.sampleRate;
      if (phase >= 1) phase -= 1;
      source = rosenberg(phase);
      if (!p.smoothF0) {
        shimmerState = 0.92 * shimmerState + 0.08 * (1 + p.shimmer * randn(rng));
        source *= shimmerState;
      }
      source += 0.035 * randn(rng);
      if (!p.vocoderHf) source += 0.02 * randn(rng);
    } else if (env[i] > 0.04) {
      source = 0.55 * randn(rng);
    }

    const y =
      resonate(r1, source, formants[0], 80, p.sampleRate) * 1.0 +
      resonate(r2, source, formants[1], 110, p.sampleRate) * 0.72 +
      resonate(r3, source, formants[2], 160, p.sampleRate) * 0.38 +
      resonate(r4, source, 3600 + formants[2] * 0.15, 220, p.sampleRate) * 0.16;

    let sample = y * env[i] * 0.22;

    if (!p.vocoderHf && env[i] > 0.28 && env[i] < 0.5) {
      sample += 0.03 * fricativeHf(rng);
    }
    if (p.vocoderHf && env[i] > 0.08) {
      sample += 0.055 * hfBuzz(i, p.sampleRate, rng);
    }

    if (!p.digitalSilence) {
      sample += p.noiseFloor * brownish(rng, i);
    } else if (env[i] < 0.05) {
      sample = 0;
    }

    if (p.chunkArtifacts) {
      const chunk = Math.floor(p.sampleRate * 0.32);
      if (i > 0 && i % chunk === 0) {
        sample += 0.32 * (rng() > 0.5 ? 1 : -1);
        r1.y1 *= -0.15;
        r2.y2 *= -0.2;
        phase = 0;
      }
    }

    out[i] = sample;
    void t;
  }

  peakNormalize(out, 0.89);
  if (p.digitalSilence) {
    for (let i = 0; i < n; i++) {
      if (env[i] < 0.05) out[i] = 0;
    }
  }
  return out;
}

function paintEnvelopeAndPitch(
  p: SpeechParams,
  rng: () => number,
  env: Float32Array,
  f0Track: Float32Array,
): void {
  const n = env.length;
  const sr = p.sampleRate;
  let cursor = Math.floor(0.08 * sr);

  while (cursor < n - Math.floor(0.12 * sr)) {
    const syllables = 3 + Math.floor(rng() * 3);
    for (let s = 0; s < syllables && cursor < n; s++) {
      const cons = Math.floor((0.035 + rng() * 0.04) * sr);
      const vow = Math.floor((0.13 + rng() * 0.11) * sr);
      const gap = Math.floor((0.025 + rng() * 0.03) * sr);
      writeRamp(env, cursor, cons, 0.35);
      cursor += cons;
      writeRamp(env, cursor, vow, 1);
      cursor += vow;
      writeRamp(env, cursor, gap, 0.02);
      cursor += gap;
    }
    const pause = Math.floor((0.16 + rng() * 0.12) * sr);
    writeRamp(env, cursor, pause, 0);
    cursor += pause;
  }

  for (let i = 0; i < n; i++) {
    const t = i / sr;
    if (p.smoothF0) {
      f0Track[i] = p.f0Base + 4.5 * Math.sin(2 * Math.PI * 0.22 * t);
    } else {
      f0Track[i] =
        p.f0Base +
        16 * Math.sin(2 * Math.PI * 0.37 * t) +
        5.5 * Math.sin(2 * Math.PI * 1.9 * t + 0.6) +
        2.2 * Math.sin(2 * Math.PI * 4.4 * t);
    }
  }
}

function writeRamp(env: Float32Array, start: number, len: number, target: number): void {
  const attack = Math.max(1, Math.floor(len * 0.18));
  for (let i = 0; i < len && start + i < env.length; i++) {
    const idx = start + i;
    const prev = idx > 0 ? env[idx - 1] : 0;
    if (i < attack) {
      env[idx] = prev + ((target - prev) * (i + 1)) / attack;
    } else {
      env[idx] = target;
    }
  }
}

function rosenberg(phase: number): number {
  if (phase < 0.4) {
    const x = phase / 0.4;
    return 0.5 * (1 - Math.cos(Math.PI * x));
  }
  if (phase < 0.56) {
    const x = (phase - 0.4) / 0.16;
    return Math.cos(0.5 * Math.PI * x);
  }
  return 0;
}

function resonate(r: Resonator, x: number, freq: number, bw: number, sr: number): number {
  const rr = Math.exp((-Math.PI * bw) / sr);
  const theta = (2 * Math.PI * freq) / sr;
  const y = x + 2 * rr * Math.cos(theta) * r.y1 - rr * rr * r.y2;
  r.y2 = r.y1;
  r.y1 = y;
  return y * (1 - rr);
}

let fricLp = 0;
function fricativeHf(rng: () => number): number {
  const n = randn(rng);
  fricLp = 0.35 * fricLp + 0.65 * n;
  return n - fricLp;
}

function hfBuzz(i: number, sr: number, rng: () => number): number {
  const t = i / sr;
  return (
    0.55 * Math.sin(2 * Math.PI * 4650 * t) +
    0.4 * Math.sin(2 * Math.PI * 6120 * t + 0.7) +
    0.35 * Math.sin(2 * Math.PI * 7380 * t + 1.4) +
    0.45 * randn(rng)
  );
}

let brownState = 0;
function brownish(rng: () => number, i: number): number {
  if (i === 0) brownState = 0;
  brownState = 0.97 * brownState + 0.03 * randn(rng);
  return brownState + 0.35 * randn(rng);
}

function applySpeakerphone(input: Float32Array, sr: number, seed: number): Float32Array {
  const rng = mulberry32(seed);
  const d1 = Math.round(0.0092 * sr);
  const d2 = Math.round(0.0175 * sr);
  const d3 = Math.round(0.026 * sr);
  const wet = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) {
    const a = input[i];
    const b = i >= d1 ? input[i - d1] : 0;
    const c = i >= d2 ? input[i - d2] : 0;
    const d = i >= d3 ? input[i - d3] : 0;
    wet[i] = a + 0.78 * b + 0.55 * c + 0.36 * d;
  }
  bandLimit(wet, sr, 220, 5200);
  const tail = Math.round(0.045 * sr);
  const reverbed = new Float32Array(wet.length);
  for (let i = 0; i < wet.length; i++) {
    let acc = wet[i];
    if (i >= tail) acc += 0.28 * wet[i - tail];
    if (i >= tail * 2) acc += 0.16 * wet[i - tail * 2];
    reverbed[i] = Math.tanh(acc * 1.12) + 0.004 * randn(rng);
  }
  wet.set(reverbed);
  peakNormalize(wet, 0.86);
  return wet;
}

function applyTelephony(input: Float32Array, sr: number, seed: number): Float32Array {
  const rng = mulberry32(seed);
  const out = new Float32Array(input.length);
  out.set(input);
  bandLimit(out, sr, 300, 3400);
  lowpass(out, sr, 3400);
  for (let i = 0; i < out.length; i++) {
    const t = i / sr;
    const line = 0.008 * Math.sin(2 * Math.PI * 50 * t) + 0.006 * randn(rng);
    out[i] = muLaw(out[i] * 0.92 + line);
  }
  lowpass(out, sr, 3400);
  lowpass(out, sr, 3400);
  peakNormalize(out, 0.84);
  return out;
}

function bandLimit(samples: Float32Array, sr: number, lo: number, hi: number): void {
  highpass(samples, sr, lo);
  lowpass(samples, sr, hi);
  lowpass(samples, sr, hi);
}

function lowpass(samples: Float32Array, sr: number, cutoff: number): void {
  const x = Math.exp((-2 * Math.PI * cutoff) / sr);
  let y = 0;
  for (let i = 0; i < samples.length; i++) {
    y = (1 - x) * samples[i] + x * y;
    samples[i] = y;
  }
}

function highpass(samples: Float32Array, sr: number, cutoff: number): void {
  const x = Math.exp((-2 * Math.PI * cutoff) / sr);
  let y = 0;
  let prevX = 0;
  for (let i = 0; i < samples.length; i++) {
    const cur = samples[i];
    y = x * (y + cur - prevX);
    prevX = cur;
    samples[i] = y;
  }
}

function muLaw(x: number): number {
  const mu = 255;
  const s = Math.sign(x) || 1;
  const y = (s * Math.log(1 + mu * Math.min(1, Math.abs(x)))) / Math.log(1 + mu);
  const q = Math.round(((y + 1) / 2) * mu) / mu;
  const yr = q * 2 - 1;
  return (s / mu) * ((1 + mu) ** Math.abs(yr) - 1);
}

function peakNormalize(samples: Float32Array, peak: number): void {
  let max = 1e-9;
  for (let i = 0; i < samples.length; i++) max = Math.max(max, Math.abs(samples[i]));
  const g = peak / max;
  for (let i = 0; i < samples.length; i++) samples[i] *= g;
}

function seedFor(id: ScenarioId): number {
  switch (id) {
    case "genuine-human":
      return 101;
    case "vocoder-clone":
      return 202;
    case "speakerphone-replay":
      return 303;
    case "noisy-telephony":
      return 404;
  }
}
