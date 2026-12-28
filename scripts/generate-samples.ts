import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { encodeWavPcm16 } from "../src/dsp/wav.ts";
import { DEMO_SAMPLE_RATE, synthesizeScenario, type ScenarioId } from "../src/dsp/synthesize.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = join(root, "public", "samples");
mkdirSync(outDir, { recursive: true });

const ids: ScenarioId[] = [
  "genuine-human",
  "vocoder-clone",
  "speakerphone-replay",
  "noisy-telephony",
];

for (const id of ids) {
  const samples = synthesizeScenario(id);
  const wav = encodeWavPcm16(samples, DEMO_SAMPLE_RATE);
  const path = join(outDir, `${id}.wav`);
  writeFileSync(path, Buffer.from(wav));
  console.log(`wrote ${path} (${samples.length} samples, ${(samples.length / DEMO_SAMPLE_RATE).toFixed(2)}s)`);
}
