export async function sha256Hex(data: ArrayBuffer | Uint8Array): Promise<string> {
  const bytes = data instanceof Uint8Array ? new Uint8Array(data) : new Uint8Array(data);
  const digest = await crypto.subtle.digest("SHA-256", bytes.buffer);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export function float32ToBytes(samples: Float32Array): Uint8Array {
  return new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength);
}

export async function hashAudioBuffer(samples: Float32Array, sampleRate: number): Promise<string> {
  const header = new ArrayBuffer(8);
  const view = new DataView(header);
  view.setUint32(0, sampleRate, true);
  view.setUint32(4, samples.length, true);
  const pcm = float32ToBytes(samples);
  const packed = new Uint8Array(8 + pcm.byteLength);
  packed.set(new Uint8Array(header), 0);
  packed.set(pcm, 8);
  return sha256Hex(packed.buffer);
}
