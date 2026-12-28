export interface YinFrame {
  f0: number;
  periodicity: number;
  voiced: boolean;
}

/**
 * YIN fundamental-frequency estimator (de Cheveigné & Kawahara, 2002).
 * Returns F0 in Hz, or 0 when the frame is unvoiced.
 */
export function yinFrame(
  frame: ArrayLike<number>,
  sampleRate: number,
  fMin = 70,
  fMax = 400,
  threshold = 0.15,
): YinFrame {
  const n = frame.length;
  const tauMin = Math.max(2, Math.floor(sampleRate / fMax));
  const tauMax = Math.min(Math.floor(n / 2) - 1, Math.ceil(sampleRate / fMin));
  if (tauMax <= tauMin + 2) {
    return { f0: 0, periodicity: 0, voiced: false };
  }

  const diff = new Float64Array(tauMax + 1);
  for (let tau = 1; tau <= tauMax; tau++) {
    let sum = 0;
    const limit = n - tau;
    for (let i = 0; i < limit; i++) {
      const d = frame[i] - frame[i + tau];
      sum += d * d;
    }
    diff[tau] = sum;
  }

  const cmnd = new Float64Array(tauMax + 1);
  cmnd[0] = 1;
  let running = 0;
  for (let tau = 1; tau <= tauMax; tau++) {
    running += diff[tau];
    cmnd[tau] = running === 0 ? 1 : (diff[tau] * tau) / running;
  }

  let tauEst = -1;
  for (let tau = tauMin; tau <= tauMax; tau++) {
    if (cmnd[tau] < threshold) {
      while (tau + 1 <= tauMax && cmnd[tau + 1] < cmnd[tau]) tau++;
      tauEst = tau;
      break;
    }
  }

  if (tauEst < 0) {
    let best = tauMin;
    for (let tau = tauMin + 1; tau <= tauMax; tau++) {
      if (cmnd[tau] < cmnd[best]) best = tau;
    }
    if (cmnd[best] > 0.45) {
      return { f0: 0, periodicity: 1 - cmnd[best], voiced: false };
    }
    tauEst = best;
  }

  const tau = parabolicTau(cmnd, tauEst);
  const f0 = sampleRate / tau;
  const periodicity = Math.max(0, 1 - cmnd[tauEst]);
  const voiced = f0 >= fMin && f0 <= fMax && periodicity >= 0.55;
  return { f0: voiced ? f0 : 0, periodicity, voiced };
}

function parabolicTau(cmnd: Float64Array, tau: number): number {
  if (tau <= 0 || tau >= cmnd.length - 1) return tau;
  const s0 = cmnd[tau - 1];
  const s1 = cmnd[tau];
  const s2 = cmnd[tau + 1];
  const denom = 2 * (2 * s1 - s2 - s0);
  if (Math.abs(denom) < 1e-12) return tau;
  return tau + (s2 - s0) / denom;
}

export function trackPitch(
  samples: Float32Array,
  sampleRate: number,
  frameLen: number,
  hop: number,
): YinFrame[] {
  const frames: YinFrame[] = [];
  const window = new Float32Array(frameLen);
  for (let start = 0; start + frameLen <= samples.length; start += hop) {
    for (let i = 0; i < frameLen; i++) window[i] = samples[start + i];
    frames.push(yinFrame(window, sampleRate));
  }
  return frames;
}
