import { decodeWav, mixToMono } from "../dsp/wav";

export interface DecodedAudio {
  samples: Float32Array;
  sampleRate: number;
  rawBytes: ArrayBuffer;
}

export async function decodeAudioBlob(blob: Blob): Promise<DecodedAudio> {
  const rawBytes = await blob.arrayBuffer();
  const header = new Uint8Array(rawBytes.slice(0, 12));
  const isWav =
    header.length === 12 &&
    String.fromCharCode(...header.slice(0, 4)) === "RIFF" &&
    String.fromCharCode(...header.slice(8, 12)) === "WAVE";
  if (isWav) {
    try {
      const decoded = decodeWav(rawBytes);
      return { samples: decoded.samples, sampleRate: decoded.sampleRate, rawBytes };
    } catch {
      // Compressed or unsupported WAV falls through to the browser decoder.
    }
  }
  const ctx = new AudioContext();
  try {
    const decoded = await ctx.decodeAudioData(rawBytes.slice(0));
    const channels = Array.from({ length: decoded.numberOfChannels }, (_, i) => decoded.getChannelData(i));
    return {
      samples: mixToMono(channels.map((ch) => new Float32Array(ch))),
      sampleRate: decoded.sampleRate,
      rawBytes,
    };
  } finally {
    await ctx.close();
  }
}

export async function fetchSample(path: string): Promise<DecodedAudio> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Failed to load ${path}`);
  const blob = await res.blob();
  return decodeAudioBlob(blob);
}

export function playPcm(samples: Float32Array, sampleRate: number): void {
  const ctx = new AudioContext();
  const buffer = ctx.createBuffer(1, samples.length, sampleRate);
  buffer.getChannelData(0).set(samples);
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(ctx.destination);
  src.start();
  src.onended = () => void ctx.close();
}
