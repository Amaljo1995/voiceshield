import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { analyzePcm } from "../src/dsp/analyze.ts";
import { decodeWav } from "../src/dsp/wav.ts";
import { synthesizeChallengeResponse, synthesizeScenario, type ScenarioId } from "../src/dsp/synthesize.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");

const expected: Record<ScenarioId, { min: number; max: number; gate: string }> = {
  "genuine-human": { min: 0, max: 34, gate: "ALLOW" },
  "noisy-telephony": { min: 0, max: 34, gate: "ALLOW" },
  "speakerphone-replay": { min: 35, max: 69, gate: "STEP-UP CHALLENGE" },
  "vocoder-clone": { min: 70, max: 100, gate: "BLOCK & ESCALATE" },
};

let failed = 0;

function report(label: string, samples: Float32Array, sampleRate: number, expect?: { min: number; max: number; gate: string }) {
  const result = analyzePcm(samples, sampleRate);
  const signals = result.signals.map((s) => `${s.id}=${s.score}`).join(" ");
  console.log(
    `${label}: risk=${result.riskScore} gate=${result.gate} ci=${result.confidenceInterval.join("-")} conf=${result.confidence} ${result.analysisMs.toFixed(1)}ms | ${signals}`,
  );
  for (const s of result.signals) {
    console.log(`   ${s.id} metrics`, s.metrics);
  }
  if (expect) {
    if (result.riskScore < expect.min || result.riskScore > expect.max || result.gate !== expect.gate) {
      console.error(`   FAIL expected ${expect.gate} in [${expect.min}, ${expect.max}]`);
      failed++;
    } else {
      console.log("   PASS");
    }
  }
  return result;
}

for (const id of Object.keys(expected) as ScenarioId[]) {
  const wavPath = join(root, "public", "samples", `${id}.wav`);
  const buf = readFileSync(wavPath);
  const wav = decodeWav(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  report(id, wav.samples, wav.sampleRate, expected[id]);
}

const human = synthesizeChallengeResponse("human");
const clone = synthesizeChallengeResponse("clone");
const humanRes = report("challenge-human", human.samples, human.sampleRate);
const cloneRes = report("challenge-clone", clone.samples, clone.sampleRate);
if (humanRes.riskScore >= 50) {
  console.error("FAIL challenge human response should look natural");
  failed++;
}
if (cloneRes.riskScore < 55) {
  console.error("FAIL challenge clone response should look synthetic");
  failed++;
}

const again = analyzePcm(synthesizeScenario("vocoder-clone"), 16000);
const once = analyzePcm(synthesizeScenario("vocoder-clone"), 16000);
if (again.riskScore !== once.riskScore) {
  console.error("FAIL analyzer is not deterministic");
  failed++;
}

if (failed) {
  console.error(`\n${failed} check(s) failed`);
  process.exit(1);
}
console.log("\nAll DSP checks passed");
