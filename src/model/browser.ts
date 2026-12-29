import * as ort from "onnxruntime-web";
import { MODEL_ASSET_URLS, MODEL_ID, MODEL_REVISION, TARGET_SAMPLE_RATE } from "./constants";
import {
  aggregateProbabilities,
  gateForProbability,
  normalizeWindow,
  resampleLinear,
  riskFromProbability,
  slidingWindows,
  softmaxSpoof,
  windowBounds,
  type WindowScore,
} from "./pipeline";
import { AGGREGATION, BLOCK_THRESHOLD, MAX_DURATION_SEC, STEP_UP_THRESHOLD } from "./constants";

export interface ModelVerdict {
  model_id: string;
  model_revision: string;
  runtime: string;
  sample_rate: number;
  source_sample_rate: number;
  duration_sec: number;
  spoof_probability: number;
  risk_score: number;
  gate: "ALLOW" | "STEP-UP CHALLENGE" | "BLOCK & ESCALATE";
  aggregation: string;
  step_up_threshold: number;
  block_threshold: number;
  windows: WindowScore[];
  latency_ms: number;
}

let sessionPromise: Promise<ort.InferenceSession> | null = null;
let progressListener: ((loaded: number, total: number) => void) | null = null;

const MODEL_CACHE = "voiceshield-model-v1";

function configureWasm(): void {
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.wasm.numThreads = 1;
}

export function onModelLoadProgress(listener: ((loaded: number, total: number) => void) | null): void {
  progressListener = listener;
}

async function readWithProgress(response: Response): Promise<ArrayBuffer> {
  const total = Number(response.headers.get("content-length") || 0);
  if (!response.body) return response.arrayBuffer();
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    progressListener?.(loaded, total || loaded);
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  progressListener?.(loaded, total || loaded);
  return bytes.buffer;
}

async function loadModelBytes(): Promise<ArrayBuffer> {
  let lastError = "model file not found";
  const cache = "caches" in globalThis ? await caches.open(MODEL_CACHE) : null;
  for (const url of MODEL_ASSET_URLS) {
    if (cache) {
      const cached = await cache.match(url);
      if (cached) {
        progressListener?.(1, 1);
        return cached.arrayBuffer();
      }
    }
    const response = await fetch(url);
    if (!response.ok) {
      lastError = `${url} -> ${response.status}`;
      continue;
    }
    const bytes = await readWithProgress(response);
    if (cache) {
      await cache.put(url, new Response(bytes.slice(0), { headers: { "content-type": "application/octet-stream" } }));
    }
    return bytes;
  }
  throw new Error(`Could not load anti-spoofing model (${lastError})`);
}

async function getSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    configureWasm();
    sessionPromise = loadModelBytes().then((bytes) =>
      ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }),
    );
  }
  return sessionPromise;
}

export async function preloadBrowserModel(): Promise<void> {
  await getSession();
}

export async function analyzeInBrowser(samples: Float32Array, sampleRate: number): Promise<ModelVerdict> {
  const started = performance.now();
  const session = await getSession();
  const mono = resampleLinear(samples, sampleRate, TARGET_SAMPLE_RATE);
  const duration = mono.length / TARGET_SAMPLE_RATE;
  if (duration > MAX_DURATION_SEC) throw new Error(`clip longer than ${MAX_DURATION_SEC} seconds`);
  const windows = slidingWindows(mono);
  const scored: WindowScore[] = [];
  const inputName = session.inputNames[0];
  for (const { start, chunk } of windows) {
    const features = normalizeWindow(chunk);
    const tensor = new ort.Tensor("float32", features, [1, features.length]);
    const output = await session.run({ [inputName]: tensor });
    const logits = output[session.outputNames[0]].data as Float32Array;
    const bounds = windowBounds(start, chunk.length, mono.length);
    scored.push({ ...bounds, spoof_probability: softmaxSpoof(logits) });
  }
  const spoof = aggregateProbabilities(scored.map((window) => window.spoof_probability));
  return {
    model_id: MODEL_ID,
    model_revision: MODEL_REVISION,
    runtime: "onnxruntime-web",
    sample_rate: TARGET_SAMPLE_RATE,
    source_sample_rate: sampleRate,
    duration_sec: Math.round(duration * 1000) / 1000,
    spoof_probability: spoof,
    risk_score: riskFromProbability(spoof),
    gate: gateForProbability(spoof),
    aggregation: AGGREGATION,
    step_up_threshold: STEP_UP_THRESHOLD,
    block_threshold: BLOCK_THRESHOLD,
    windows: scored,
    latency_ms: Math.round((performance.now() - started) * 100) / 100,
  };
}
