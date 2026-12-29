import { chromium } from "playwright";
import { mkdirSync, writeFileSync } from "node:fs";

const base = process.env.VOICESHIELD_URL ?? "http://127.0.0.1:8080";
const outDir = "/opt/cursor/artifacts";
mkdirSync(outDir, { recursive: true });

const browser = await chromium.launch({
  channel: "chrome",
  args: ["--autoplay-policy=no-user-gesture-required"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1200 } });
const errors = [];
page.on("pageerror", (err) => errors.push(String(err)));
page.on("console", (msg) => {
  if (msg.type() === "error") errors.push(msg.text());
});

await page.goto(base, { waitUntil: "networkidle" });
await page.getByText("VoiceShield").first().waitFor();

async function analyzeScenario(label) {
  await page.getByRole("button", { name: "Live Console" }).click();
  const before = (await page.locator(".side .mono").textContent().catch(() => "")) ?? "";
  await page.getByRole("button", { name: new RegExp(label) }).click();
  const started = Date.now();
  while (Date.now() - started < 90000) {
    await page.getByRole("button", { name: "Live Console" }).click();
    const hash = (await page.locator(".side .mono").textContent().catch(() => "")) ?? "";
    const gate = (await page.locator(".side .gate").textContent().catch(() => "")) ?? "";
    const model = (await page.locator(".model-card strong").textContent().catch(() => "")) ?? "";
    if (gate && hash && hash !== before && model.includes("voice-deepfake-guard-small-en")) {
      const score = Number(await page.locator(".side .gauge text").first().textContent());
      const spoof = (await page.locator(".model-card").textContent()) ?? "";
      const latency = (await page.locator(".side .meta-row").nth(2).textContent().catch(() => "")) ?? "";
      return { score, gate: gate.trim(), model: model.trim(), spoof, latency };
    }
    await page.waitForTimeout(200);
  }
  throw new Error(`Timed out analyzing ${label}`);
}

const genuine = await analyzeScenario("Synthetic genuine-style probe");
await page.screenshot({ path: `${outDir}/voiceshield_model_genuine_probe.png`, fullPage: true });
const vocoder = await analyzeScenario("Synthetic vocoder probe");
await page.screenshot({ path: `${outDir}/voiceshield_model_vocoder_probe.png`, fullPage: true });
const replay = await analyzeScenario("Synthetic replay probe");
const telephony = await analyzeScenario("Synthetic telephony probe");

let failed = 0;
for (const [name, result] of [
  ["genuine-probe", genuine],
  ["vocoder-probe", vocoder],
  ["replay-probe", replay],
  ["telephony-probe", telephony],
]) {
  const ok = Boolean(result.gate) && result.model.includes("Tamarillo/voice-deepfake-guard-small-en") && /Spoof probability/.test(result.spoof);
  console.log(`${name}: score=${result.score} gate=${result.gate} ${ok ? "PASS" : "FAIL"}`);
  if (!ok) failed++;
}

await page.getByRole("button", { name: "Challenge Gate", exact: true }).click();
await page.getByRole("button", { name: /Simulate fast synthetic reply/ }).click();
await page.getByText(/Liveness (passed|failed)/).waitFor({ timeout: 90000 });
const humanOutcome = (await page.locator(".banner").last().textContent()) ?? "";
console.log(`challenge-human: ${humanOutcome.trim()}`);
await page.screenshot({ path: `${outDir}/voiceshield_challenge_gate.png`, fullPage: true });

await page.getByRole("button", { name: /Simulate clone pipeline/ }).click();
await page.getByText(/Liveness (passed|failed)/).waitFor({ timeout: 90000 });
const cloneOutcome = (await page.locator(".banner").last().textContent()) ?? "";
console.log(`challenge-clone: ${cloneOutcome.trim()}`);

await page.getByRole("button", { name: "Forensic Log" }).click();
const downloadPromise = page.waitForEvent("download");
await page.getByRole("button", { name: /Download JSON evidence packet/ }).first().click();
const download = await downloadPromise;
const jsonPath = `${outDir}/voiceshield_evidence_sample.json`;
await download.saveAs(jsonPath);
const packet = JSON.parse(await (await import("node:fs/promises")).readFile(jsonPath, "utf8"));
if (!packet.incident?.audioSha256 || packet.incident.audioSha256.length !== 64 || !packet.incident?.modelId) {
  console.error("forensic JSON missing SHA-256 or model id");
  failed++;
} else {
  console.log(`forensic-json: PASS hash=${packet.incident.audioSha256.slice(0, 12)}… model=${packet.incident.modelId}`);
}
await page.screenshot({ path: `${outDir}/voiceshield_forensic_log.png`, fullPage: true });

await page.getByRole("button", { name: "العربية" }).click();
await page.waitForFunction(() => document.documentElement.dir === "rtl");
console.log("arabic-rtl: PASS");

if (errors.length) {
  console.error("page errors", errors);
  failed++;
}

await browser.close();
writeFileSync(
  `${outDir}/voiceshield_e2e_summary.json`,
  JSON.stringify({ genuine, vocoder, replay, telephony, humanOutcome, cloneOutcome, failed, errors }, null, 2),
);
if (failed) process.exit(1);
console.log("E2E demo checks passed");
