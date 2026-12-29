import { encodeWavPcm16 } from "../dsp/wav";
import { analyzeInBrowser, type ModelVerdict } from "./browser";

export type { ModelVerdict };

async function apiAvailable(): Promise<boolean> {
  try {
    const response = await fetch("/api/v1/health", { method: "GET" });
    if (!response.ok) return false;
    const body = (await response.json()) as { ok?: boolean };
    return body.ok === true;
  } catch {
    return false;
  }
}

export async function analyzeWithModel(samples: Float32Array, sampleRate: number): Promise<ModelVerdict> {
  if (await apiAvailable()) {
    const wav = encodeWavPcm16(samples, sampleRate);
    const form = new FormData();
    form.append("file", new Blob([wav], { type: "audio/wav" }), "clip.wav");
    const response = await fetch("/api/v1/analyze", { method: "POST", body: form });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || `analyze failed (${response.status})`);
    }
    return (await response.json()) as ModelVerdict;
  }
  return analyzeInBrowser(samples, sampleRate);
}
