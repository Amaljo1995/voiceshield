import { hann, magnitudeSpectrum, nextPow2 } from "./fft";
import { trackPitch, type YinFrame } from "./yin";
import {
  clamp,
  gateForScore,
  lerpScore,
  type AnalysisResult,
  type SignalScore,
} from "./types";

const ANALYSIS_RATE_TARGET = 16000;

export function analyzePcm(input: Float32Array, sampleRate: number): AnalysisResult {
  const t0 = nowMs();
  const { samples, sr } = maybeDownsample(input, sampleRate);
  const frameLen = Math.round(0.04 * sr);
  const hop = Math.round(0.01 * sr);
  const fftSize = nextPow2(Math.max(512, frameLen));
  const window = hann(frameLen);
  const nyquist = sr / 2;

  const frames: FrameFeat[] = [];
  const spectrogram: Float32Array[] = [];
  const specHop = Math.max(1, Math.round(framesExpected(samples.length, frameLen, hop) / 180));
  const ltas = new Float64Array(fftSize / 2 + 1);
  let ltasCount = 0;

  for (let start = 0, idx = 0; start + frameLen <= samples.length; start += hop, idx++) {
    const frame = samples.subarray(start, start + frameLen);
    const mag = magnitudeSpectrum(frame, fftSize, window);
    const rms = frameRms(frame);
    frames.push(extractFrame(mag, sr, fftSize, rms));
    if (rms > 0.02) {
      for (let k = 0; k < mag.length; k++) ltas[k] += mag[k];
      ltasCount++;
    }
    if (idx % specHop === 0) spectrogram.push(downsampleMag(mag, 96));
  }
  if (ltasCount > 0) {
    for (let k = 0; k < ltas.length; k++) ltas[k] /= ltasCount;
  }

  const pitch = trackPitch(samples, sr, frameLen, hop);
  const channel = measureChannel(samples, sr, ltas);
  const hf = scoreHfVocoder(frames, channel, sr, nyquist);
  const pj = scorePitch(pitch);
  const sg = scoreSilence(samples, frames);
  const tc = scoreTemporal(frames, samples, hop, sr);

  const replayHeavy = hf.metrics.replayIndex > 0.58;
  const riskRaw = replayHeavy
    ? 0.44 * hf.score + 0.2 * pj.score + 0.2 * sg.score + 0.16 * tc.score
    : 0.26 * hf.score + 0.3 * pj.score + 0.26 * sg.score + 0.18 * tc.score;
  const riskScore = Math.round(clamp(riskRaw, 0, 100));
  const confidence = estimateConfidence(samples, sr, pitch, frames);
  const half = Math.round(lerpScore(confidence, 0.45, 0.95, 16, 5));
  const confidenceInterval: [number, number] = [
    clamp(riskScore - half, 0, 100),
    clamp(riskScore + half, 0, 100),
  ];

  const featureVector: Record<string, number> = {
    riskScore,
    confidence,
    hfVocoder: hf.score,
    pitchJitter: pj.score,
    silenceGating: sg.score,
    temporalCoherence: tc.score,
    ...prefix("hf_", hf.metrics),
    ...prefix("f0_", pj.metrics),
    ...prefix("sil_", sg.metrics),
    ...prefix("tmp_", tc.metrics),
  };

  return {
    sampleRate: sr,
    durationSec: samples.length / sr,
    frameCount: frames.length,
    hopSec: hop / sr,
    riskScore,
    confidence,
    confidenceInterval,
    gate: gateForScore(riskScore),
    signals: [hf, pj, sg, tc],
    waveformPeaks: waveformPeaks(input, 640),
    spectrogram,
    spectrogramFmax: Math.min(8000, nyquist),
    pitchTrack: Float32Array.from(pitch.map((p) => p.f0)),
    analysisMs: nowMs() - t0,
    featureVector,
  };
}

interface FrameFeat {
  rms: number;
  rmsDb: number;
  centroid: number;
  flatnessHf: number;
  flatnessInband: number;
  hfRatio: number;
  hnrProxy: number;
  mag: Float32Array;
}

interface ChannelFeat {
  bandwidthHz: number;
  telephonyCliffDb: number;
  narrowband: boolean;
  replayIndex: number;
  ltasFlatnessHf: number;
  ltasHfRatio: number;
  stationaryHfNoise: boolean;
}

function extractFrame(mag: Float32Array, sr: number, fftSize: number, rms: number): FrameFeat {
  const hzPerBin = sr / fftSize;
  return {
    rms,
    rmsDb: 20 * Math.log10(rms + 1e-12),
    centroid: spectralCentroid(mag, hzPerBin),
    flatnessHf: spectralFlatness(mag, hzPerBin, 3500, Math.min(8000, sr / 2 - 50)),
    flatnessInband: spectralFlatness(mag, hzPerBin, 900, 3200),
    hfRatio: bandEnergy(mag, hzPerBin, 3500, 8000) / (bandEnergy(mag, hzPerBin, 300, 3500) + 1e-12),
    hnrProxy: harmonicPeakiness(mag, hzPerBin),
    mag,
  };
}

function measureChannel(samples: Float32Array, sr: number, ltas: Float64Array): ChannelFeat {
  const mag = Float32Array.from(ltas);
  const hzPerBin = sr / ((mag.length - 1) * 2);
  const bandwidthHz = estimateBandwidth(mag, hzPerBin);
  const eSpeech = bandEnergy(mag, hzPerBin, 1800, 3200);
  const eAbove = bandEnergy(mag, hzPerBin, 3800, Math.min(5600, sr / 2 - 50));
  const telephonyCliffDb = 10 * Math.log10((eSpeech + 1e-12) / (eAbove + 1e-12));
  const ltasHfRatio = bandEnergy(mag, hzPerBin, 3500, 8000) / (bandEnergy(mag, hzPerBin, 300, 3500) + 1e-12);
  const narrowband = (bandwidthHz < 4300 && ltasHfRatio < 0.04) || telephonyCliffDb > 14;
  const stationaryHfNoise = measureStationaryHf(samples, sr);
  return {
    bandwidthHz,
    telephonyCliffDb,
    narrowband,
    replayIndex: spectralRippleIndex(mag, hzPerBin),
    ltasFlatnessHf: spectralFlatness(mag, hzPerBin, 3500, Math.min(8000, sr / 2 - 50)),
    ltasHfRatio,
    stationaryHfNoise,
  };
}

function measureStationaryHf(samples: Float32Array, sr: number): boolean {
  const hop = Math.round(0.02 * sr);
  const win = Math.round(0.04 * sr);
  const speechHf: number[] = [];
  const silenceHf: number[] = [];
  for (let start = 0; start + win <= samples.length; start += hop) {
    let rms = 0;
    let hf = 0;
    let prev = 0;
    for (let i = 0; i < win; i++) {
      const x = samples[start + i];
      rms += x * x;
      const hp = x - prev;
      prev = x;
      hf += hp * hp;
    }
    rms = Math.sqrt(rms / win);
    hf = Math.sqrt(hf / win);
    if (rms > 0.04) speechHf.push(hf);
    else if (rms < 0.012) silenceHf.push(hf);
  }
  if (speechHf.length < 4 || silenceHf.length < 3) return false;
  const s = median(speechHf);
  const z = median(silenceHf);
  return z > 0.004 && z / (s + 1e-9) > 0.28;
}

function spectralRippleIndex(mag: Float32Array, hzPerBin: number): number {
  const i0 = Math.max(2, Math.floor(400 / hzPerBin));
  const i1 = Math.min(mag.length - 2, Math.floor(3200 / hzPerBin));
  if (i1 - i0 < 24) return 0;
  const logMag: number[] = [];
  for (let i = i0; i <= i1; i++) logMag.push(Math.log(mag[i] + 1e-12));
  const smooth: number[] = [];
  const radius = Math.max(2, Math.round(180 / hzPerBin));
  for (let i = 0; i < logMag.length; i++) {
    let acc = 0;
    let n = 0;
    for (let k = i - radius; k <= i + radius; k++) {
      if (k >= 0 && k < logMag.length) {
        acc += logMag[k];
        n++;
      }
    }
    smooth.push(logMag[i] - acc / n);
  }
  const minLag = Math.max(2, Math.round(70 / hzPerBin));
  const maxLag = Math.min(smooth.length - 2, Math.round(220 / hzPerBin));
  let best = 0;
  let energy = 0;
  for (const v of smooth) energy += v * v;
  energy = energy / smooth.length || 1;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let acc = 0;
    for (let i = 0; i < smooth.length - lag; i++) acc += smooth[i] * smooth[i + lag];
    const corr = acc / ((smooth.length - lag) * energy);
    if (corr > best) best = corr;
  }
  return Math.max(0, best);
}

function scoreHfVocoder(
  frames: FrameFeat[],
  channel: ChannelFeat,
  sr: number,
  nyquist: number,
): SignalScore {
  const voiced = frames.filter((f) => f.rmsDb > -38);
  const harmonicFrames = voiced.filter((f) => f.hnrProxy > 0.08);
  const use = harmonicFrames.length >= 8 ? harmonicFrames : voiced.length ? voiced : frames;
  const flatnessHf = median(use.map((f) => f.flatnessHf));
  const flatnessInband = median(use.map((f) => f.flatnessInband));
  const hfRatio = median(use.map((f) => f.hfRatio));
  const peakiness = median(use.map((f) => f.hnrProxy));
  const centroid = median(use.map((f) => f.centroid));
  const narrow = channel.narrowband || nyquist < 5000;

  const hfUsable = Math.max(hfRatio, channel.ltasHfRatio) > 0.03;
  let flatnessRisk = 12;
  if (hfUsable && !channel.stationaryHfNoise) {
    flatnessRisk = narrow
      ? lerpScore(flatnessInband, 0.28, 0.7, 10, 42)
      : lerpScore(flatnessHf, 0.28, 0.72, 12, 90);
  }

  let hfEnergyRisk = 10;
  if (channel.stationaryHfNoise || channel.telephonyCliffDb > 10) {
    hfEnergyRisk = 12;
  } else if (hfUsable && !narrow) {
    const ratio = Math.max(hfRatio, channel.ltasHfRatio);
    if (ratio > 0.22 && flatnessHf > 0.55) hfEnergyRisk = lerpScore(ratio, 0.22, 0.7, 62, 96);
    else hfEnergyRisk = lerpScore(ratio, 0.03, 0.16, 10, 28);
  }

  const harmonicRisk =
    peakiness > 0.78 ? lerpScore(peakiness, 0.78, 0.95, 42, 78) : lerpScore(peakiness, 0.2, 0.55, 28, 10);

  const replayRisk = lerpScore(channel.replayIndex, 0.4, 0.75, 8, 92);

  let score = Math.round(
    clamp(
      narrow
        ? 0.22 * flatnessRisk + 0.14 * harmonicRisk + 0.18 * hfEnergyRisk + 0.46 * replayRisk
        : 0.34 * flatnessRisk + 0.28 * hfEnergyRisk + 0.12 * harmonicRisk + 0.26 * replayRisk,
      0,
      100,
    ),
  );
  if (channel.replayIndex > 0.58) {
    score = Math.max(score, Math.round(lerpScore(channel.replayIndex, 0.58, 0.82, 52, 78)));
  }
  if (Math.max(hfRatio, channel.ltasHfRatio) > 0.35 && flatnessHf > 0.55) {
    score = Math.max(score, 80);
  }

  return {
    id: "hf-vocoder",
    score,
    summary: narrow
      ? "Channel-aware spectral check: telephony cliff, in-band flatness, and replay comb/echo."
      : "3.5–8 kHz vocoder flatness and HF energy, harmonic regularity, and replay echo.",
    metrics: {
      bandwidthHz: round2(channel.bandwidthHz),
      telephonyCliffDb: round2(channel.telephonyCliffDb),
      narrowband: narrow ? 1 : 0,
      stationaryHfNoise: channel.stationaryHfNoise ? 1 : 0,
      spectralFlatnessHf: round4(flatnessHf),
      spectralFlatnessInband: round4(flatnessInband),
      hfEnergyRatio: round4(hfRatio),
      harmonicPeakiness: round4(peakiness),
      replayIndex: round4(channel.replayIndex),
      spectralCentroidHz: round1(centroid),
      sampleRate: sr,
    },
  };
}

function scorePitch(pitch: YinFrame[]): SignalScore {
  const f0s = pitch.filter((p) => p.voiced && p.f0 > 0).map((p) => p.f0);
  const meanF0 = mean(f0s);
  const jitter = relativeJitter(f0s);
  const contourVar = coeffVar(f0s);
  const roughness = secondDiffRms(f0s) / (meanF0 + 1e-9);
  const voicedRatio = pitch.length ? f0s.length / pitch.length : 0;
  const stableFrac = stableFraction(f0s);

  let score: number;
  if (f0s.length < 10) {
    score = 46;
  } else if (jitter < 0.0028 && stableFrac > 0.72) {
    score = lerpScore(jitter, 0.0003, 0.0028, 96, 80);
  } else if (jitter < 0.005) {
    score = lerpScore(jitter, 0.0028, 0.005, 78, 54);
  } else if (jitter < 0.0065) {
    score = lerpScore(jitter, 0.005, 0.0065, 42, 28);
  } else if (jitter <= 0.04) {
    score = lerpScore(Math.min(jitter, 0.02), 0.0065, 0.02, 22, 9);
  } else {
    score = 34;
  }

  if (f0s.length >= 10 && stableFrac > 0.8 && jitter < 0.004) score = Math.max(score, 82);
  if (f0s.length >= 10 && jitter > 0.008 && contourVar > 0.05) score = Math.min(score, 26);

  return {
    id: "pitch-jitter",
    score: Math.round(clamp(score, 0, 100)),
    summary: "YIN F0 track: natural vocal-fold jitter versus over-smoothed synthetic contours.",
    metrics: {
      voicedFrames: f0s.length,
      voicedRatio: round3(voicedRatio),
      meanF0Hz: round2(meanF0),
      relativeJitter: round5(jitter),
      contourCv: round4(contourVar),
      roughness: round5(roughness),
      stableFraction: round3(stableFrac),
    },
  };
}

function scoreSilence(samples: Float32Array, frames: FrameFeat[]): SignalScore {
  let zeros = 0;
  let nearZeros = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a === 0) zeros++;
    if (a < 1e-6) nearZeros++;
  }
  const zeroRatio = zeros / samples.length;
  const nearZeroRatio = nearZeros / samples.length;

  const speech = frames.filter((f) => f.rmsDb > -32);
  const silence = frames.filter((f) => f.rmsDb < -42);
  const speechDb = speech.length ? median(speech.map((f) => f.rmsDb)) : -20;
  const floorDb = silence.length
    ? median(silence.map((f) => f.rmsDb))
    : percentile(
        frames.map((f) => f.rmsDb),
        0.12,
      );
  const snr = speechDb - floorDb;
  const boundary = boundarySharpness(frames);
  const silenceRatio = frames.length ? silence.length / frames.length : 0;

  let score = 14;
  if (zeroRatio > 0.08 || floorDb < -78) {
    score = lerpScore(Math.max(zeroRatio, nearZeroRatio), 0.05, 0.28, 74, 98);
  } else if (floorDb < -68) {
    score = lerpScore(floorDb, -68, -82, 46, 84);
  } else if (floorDb > -62 && floorDb < -28) {
    score = 12;
  } else if (floorDb <= -62) {
    score = 28;
  }

  if (boundary > 20 && (zeroRatio > 0.04 || floorDb < -70)) {
    score = Math.max(score, 84);
  }

  return {
    id: "silence-gating",
    score: Math.round(clamp(score, 0, 100)),
    summary: "Inter-word floors, exact digital zeros, and onset/offset gate sharpness.",
    metrics: {
      zeroRatio: round4(zeroRatio),
      nearZeroRatio: round4(nearZeroRatio),
      silenceFloorDb: round2(floorDb),
      speechDb: round2(speechDb),
      estimatedSnrDb: round2(snr),
      boundarySharpnessDb: round2(boundary),
      silenceRatio: round3(silenceRatio),
    },
  };
}

function scoreTemporal(
  frames: FrameFeat[],
  samples: Float32Array,
  hop: number,
  sr: number,
): SignalScore {
  const flux: number[] = [];
  for (let i = 1; i < frames.length; i++) {
    flux.push(spectralFlux(frames[i - 1].mag, frames[i].mag));
  }
  const fluxMed = median(flux) + 1e-9;
  const fluxP95 = percentile(flux, 0.95);
  const peakiness = fluxP95 / fluxMed;
  const midVowelPeaks = midSteadyFluxPeaks(frames, flux, fluxMed * 9.5);
  const regularity = peakRegularity(midVowelPeaks);
  const discontinuities = sampleDiscontinuities(samples);
  const hopSec = hop / sr;

  let score = 12;
  if (midVowelPeaks.length >= 6) {
    score = Math.max(score, lerpScore(midVowelPeaks.length, 6, 16, 40, 72));
  }
  if (regularity > 0.42 && midVowelPeaks.length >= 4) {
    score = Math.max(score, lerpScore(regularity, 0.42, 0.82, 60, 94));
  }
  if (discontinuities.maxJump > 0.24) {
    score = Math.max(score, lerpScore(discontinuities.maxJump, 0.24, 0.42, 52, 90));
  }
  if (discontinuities.rate > 0.6) {
    score = Math.max(score, lerpScore(discontinuities.rate, 0.6, 3.5, 58, 92));
  }

  return {
    id: "temporal-coherence",
    score: Math.round(clamp(score, 0, 100)),
    summary: "Mid-vowel spectral-flux resets, periodic chunk boundaries, and sample discontinuities.",
    metrics: {
      fluxPeakiness: round3(peakiness),
      midVowelFluxPeaks: midVowelPeaks.length,
      peakRegularity: round3(regularity),
      discontinuityRate: round3(discontinuities.rate),
      maxJump: round4(discontinuities.maxJump),
      hopMs: round2(hopSec * 1000),
    },
  };
}

function midSteadyFluxPeaks(frames: FrameFeat[], flux: number[], threshold: number): number[] {
  const peaks: number[] = [];
  for (let i = 2; i < flux.length - 1; i++) {
    const steady =
      frames[i].rmsDb > -30 &&
      frames[i - 1].rmsDb > -30 &&
      Math.abs(frames[i].rmsDb - frames[i - 1].rmsDb) < 3.5;
    if (steady && flux[i] > threshold && flux[i] >= flux[i - 1] && flux[i] >= flux[i + 1]) {
      peaks.push(i);
    }
  }
  return peaks;
}

function estimateConfidence(
  samples: Float32Array,
  sr: number,
  pitch: YinFrame[],
  frames: FrameFeat[],
): number {
  const duration = samples.length / sr;
  const voiced = pitch.filter((p) => p.voiced).length;
  const durScore = clamp(duration / 4.5, 0.35, 1);
  const voiceScore = clamp(voiced / 40, 0.3, 1);
  const frameScore = clamp(frames.length / 180, 0.4, 1);
  return round3(0.4 * durScore + 0.35 * voiceScore + 0.25 * frameScore);
}

function maybeDownsample(input: Float32Array, sampleRate: number): { samples: Float32Array; sr: number } {
  if (sampleRate <= 24000) return { samples: input, sr: sampleRate };
  const target = ANALYSIS_RATE_TARGET;
  const ratio = sampleRate / target;
  const outLen = Math.floor(input.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let acc = 0;
    for (let j = start; j < end; j++) acc += input[j];
    out[i] = acc / Math.max(1, end - start);
  }
  return { samples: out, sr: target };
}

function framesExpected(n: number, frameLen: number, hop: number): number {
  return Math.max(0, Math.floor((n - frameLen) / hop) + 1);
}

function frameRms(frame: ArrayLike<number>): number {
  let acc = 0;
  for (let i = 0; i < frame.length; i++) acc += frame[i] * frame[i];
  return Math.sqrt(acc / frame.length);
}

function spectralFlatness(mag: ArrayLike<number>, hzPerBin: number, lo: number, hi: number): number {
  const i0 = Math.max(1, Math.floor(lo / hzPerBin));
  const i1 = Math.min(mag.length - 1, Math.ceil(hi / hzPerBin));
  if (i1 <= i0) return 0;
  let logSum = 0;
  let sum = 0;
  let n = 0;
  for (let i = i0; i <= i1; i++) {
    const v = mag[i] + 1e-12;
    logSum += Math.log(v);
    sum += v;
    n++;
  }
  return Math.exp(logSum / n) / (sum / n);
}

function bandEnergy(mag: ArrayLike<number>, hzPerBin: number, lo: number, hi: number): number {
  const i0 = Math.max(1, Math.floor(lo / hzPerBin));
  const i1 = Math.min(mag.length - 1, Math.ceil(hi / hzPerBin));
  let acc = 0;
  for (let i = i0; i <= i1; i++) acc += mag[i] * mag[i];
  return acc;
}

function spectralCentroid(mag: Float32Array, hzPerBin: number): number {
  let num = 0;
  let den = 0;
  for (let i = 1; i < mag.length; i++) {
    num += i * hzPerBin * mag[i];
    den += mag[i];
  }
  return den === 0 ? 0 : num / den;
}

function estimateBandwidth(mag: Float32Array, hzPerBin: number): number {
  let peak = 0;
  const iLo = Math.max(1, Math.floor(200 / hzPerBin));
  const iHi = Math.min(mag.length - 1, Math.floor(1200 / hzPerBin));
  for (let i = iLo; i <= iHi; i++) peak = Math.max(peak, mag[i]);
  const thresh = peak * 0.004;
  for (let i = mag.length - 1; i >= 1; i--) {
    if (mag[i] >= thresh) return i * hzPerBin;
  }
  return hzPerBin;
}

function harmonicPeakiness(mag: Float32Array, hzPerBin: number): number {
  const i0 = Math.max(2, Math.floor(80 / hzPerBin));
  const i1 = Math.min(mag.length - 2, Math.floor(3200 / hzPerBin));
  let peaks = 0;
  let peakSum = 0;
  let valleySum = 0;
  let valleys = 0;
  for (let i = i0; i <= i1; i++) {
    if (mag[i] > mag[i - 1] && mag[i] >= mag[i + 1] && mag[i] > mag[i - 2]) {
      peaks++;
      peakSum += mag[i];
    } else {
      valleys++;
      valleySum += mag[i];
    }
  }
  if (!peaks || !valleys) return 0;
  const ratio = peakSum / peaks / (valleySum / valleys + 1e-9);
  return clamp((ratio - 1) / 8, 0, 1);
}

function spectralFlux(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  let acc = 0;
  for (let i = 1; i < n; i++) {
    const d = b[i] - a[i];
    if (d > 0) acc += d * d;
  }
  return Math.sqrt(acc);
}

function peakRegularity(peaks: number[]): number {
  if (peaks.length < 4) return 0;
  const gaps: number[] = [];
  for (let i = 1; i < peaks.length; i++) gaps.push(peaks[i] - peaks[i - 1]);
  const m = mean(gaps);
  if (m < 4) return 0;
  const cv = std(gaps) / m;
  return clamp(1 - cv, 0, 1);
}

function sampleDiscontinuities(samples: Float32Array): { rate: number; maxJump: number } {
  let jumps = 0;
  let maxJump = 0;
  const thresh = 0.16;
  for (let i = 1; i < samples.length; i++) {
    const d = Math.abs(samples[i] - samples[i - 1]);
    if (d > maxJump) maxJump = d;
    if (d > thresh) jumps++;
  }
  return { rate: (jumps / samples.length) * 1000, maxJump };
}

function boundarySharpness(frames: FrameFeat[]): number {
  const edges: number[] = [];
  for (let i = 1; i < frames.length; i++) {
    const a = frames[i - 1].rmsDb;
    const b = frames[i].rmsDb;
    if ((a < -42 && b > -32) || (a > -32 && b < -42)) edges.push(Math.abs(b - a));
  }
  return edges.length ? median(edges) : 0;
}

function relativeJitter(f0s: number[]): number {
  if (f0s.length < 3) return 0;
  let acc = 0;
  let n = 0;
  for (let i = 1; i < f0s.length; i++) {
    const rel = Math.abs(f0s[i] - f0s[i - 1]) / ((f0s[i] + f0s[i - 1]) / 2);
    if (rel < 0.18) {
      acc += Math.abs(f0s[i] - f0s[i - 1]);
      n++;
    }
  }
  const m = mean(f0s);
  return n && m ? acc / n / m : 0;
}

function stableFraction(f0s: number[]): number {
  if (f0s.length < 3) return 0;
  let stable = 0;
  for (let i = 1; i < f0s.length; i++) {
    if (Math.abs(f0s[i] - f0s[i - 1]) < 1.2) stable++;
  }
  return stable / (f0s.length - 1);
}

function secondDiffRms(xs: number[]): number {
  if (xs.length < 3) return 0;
  let acc = 0;
  for (let i = 2; i < xs.length; i++) {
    const d = xs[i] - 2 * xs[i - 1] + xs[i - 2];
    acc += d * d;
  }
  return Math.sqrt(acc / (xs.length - 2));
}

function waveformPeaks(samples: Float32Array, buckets: number): Float32Array {
  const out = new Float32Array(buckets);
  const step = samples.length / buckets;
  for (let i = 0; i < buckets; i++) {
    const start = Math.floor(i * step);
    const end = Math.min(samples.length, Math.floor((i + 1) * step));
    let peak = 0;
    for (let j = start; j < end; j++) peak = Math.max(peak, Math.abs(samples[j]));
    out[i] = peak;
  }
  return out;
}

function downsampleMag(mag: Float32Array, bins: number): Float32Array {
  const out = new Float32Array(bins);
  const step = mag.length / bins;
  for (let i = 0; i < bins; i++) {
    const start = Math.floor(i * step);
    const end = Math.max(start + 1, Math.floor((i + 1) * step));
    let acc = 0;
    for (let j = start; j < end && j < mag.length; j++) acc = Math.max(acc, mag[j]);
    out[i] = acc;
  }
  return out;
}

function prefix(p: string, metrics: Record<string, number>): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(metrics)) out[p + k] = v;
  return out;
}

function mean(xs: number[]): number {
  if (!xs.length) return 0;
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

function std(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  let acc = 0;
  for (const x of xs) acc += (x - m) * (x - m);
  return Math.sqrt(acc / (xs.length - 1));
}

function coeffVar(xs: number[]): number {
  const m = mean(xs);
  return m === 0 ? 0 : std(xs) / Math.abs(m);
}

function median(xs: number[]): number {
  return percentile(xs, 0.5);
}

function percentile(xs: number[], p: number): number {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const idx = clamp(p, 0, 1) * (s.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return s[lo];
  return s[lo] * (hi - idx) + s[hi] * (idx - lo);
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}
function round2(n: number): number {
  return Math.round(n * 100) / 100;
}
function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}
function round4(n: number): number {
  return Math.round(n * 10000) / 10000;
}
function round5(n: number): number {
  return Math.round(n * 100000) / 100000;
}

function nowMs(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}
