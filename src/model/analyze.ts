import { decodeWav, encodeWavPcm16 } from "../dsp/wav";
import { analyzeInBrowser, onModelLoadProgress, preloadBrowserModel, type ModelVerdict } from "./browser";

export { onModelLoadProgress };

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

export async function warmModel(): Promise<"api" | "browser"> {
  if (await apiAvailable()) return "api";
  await preloadBrowserModel();
  return "browser";
}

export async function analyzeWithModel(
  samples: Float32Array,
  sampleRate: number,
  original?: { bytes: ArrayBuffer; name: string },
): Promise<ModelVerdict> {
  if (await apiAvailable()) {
    const wav = original?.bytes ?? encodeWavPcm16(samples, sampleRate);
    const form = new FormData();
    form.append("file", new Blob([wav], { type: original ? "application/octet-stream" : "audio/wav" }), original?.name ?? "clip.wav");
    const response = await fetch("/api/v1/analyze", { method: "POST", body: form });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || `analyze failed (${response.status})`);
    }
    return (await response.json()) as ModelVerdict;
  }
  if (original?.bytes) {
    try {
      const decoded = decodeWav(original.bytes);
      return analyzeInBrowser(decoded.samples, decoded.sampleRate);
    } catch {
      // Use the already decoded samples when the upload is not PCM WAV.
    }
  }
  return analyzeInBrowser(samples, sampleRate);
}
