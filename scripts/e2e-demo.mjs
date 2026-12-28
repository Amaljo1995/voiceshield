import { chromium } from "playwright";
import { mkdirSync, writeFileSync } from "node:fs";

const base = process.env.VOICESHIELD_URL ?? "http://127.0.0.1:4173";
const outDir = "/opt/cursor/artifacts";
mkdirSync(outDir, { recursive: true });

const browser = await chromium.launch({
  channel: "chrome",
  args: ["--autoplay-policy=no-user-gesture-required"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1100 } });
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
  while (Date.now() - started < 20000) {
    await page.getByRole("button", { name: "Live Console" }).click();
    const hash = (await page.locator(".side .mono").textContent().catch(() => "")) ?? "";
    const gate = (await page.locator(".side .gate").textContent().catch(() => "")) ?? "";
    if (gate && hash && hash !== before) {
      const score = Number(await page.locator(".side .gauge text").first().textContent());
      return { score, gate: gate.trim() };
    }
    await page.waitForTimeout(150);
  }
  throw new Error(`Timed out analyzing ${label}`);
}

const genuine = await analyzeScenario("Genuine caller");
const vocoder = await analyzeScenario("Neural vocoder clone");
await page.screenshot({ path: `${outDir}/voiceshield_main_analysis.png` });
const replay = await analyzeScenario("Speakerphone replay");
const telephony = await analyzeScenario("Noisy 999 telephony");

const checks = [
  ["genuine", genuine, "ALLOW", 0, 34],
  ["vocoder", vocoder, "BLOCK & ESCALATE", 70, 100],
  ["replay", replay, "STEP-UP CHALLENGE", 35, 69],
  ["telephony", telephony, "ALLOW", 0, 34],
];

let failed = 0;
for (const [name, result, gate, min, max] of checks) {
  const ok = result.gate === gate && result.score >= min && result.score <= max;
  console.log(`${name}: score=${result.score} gate=${result.gate} ${ok ? "PASS" : "FAIL"}`);
  if (!ok) failed++;
}

await analyzeScenario("Speakerphone replay");
await page.getByRole("button", { name: "Challenge Gate", exact: true }).click();
await page.getByRole("button", { name: /Simulate real human/ }).click();
await page.getByText(/Liveness passed/).waitFor({ timeout: 15000 });
console.log("challenge-human: PASS");

await page.getByRole("button", { name: /Simulate clone pipeline/ }).click();
await page.getByText(/Liveness failed/).waitFor({ timeout: 15000 });
console.log("challenge-clone: PASS");
await page.screenshot({ path: `${outDir}/voiceshield_challenge_gate.png` });

await page.getByRole("button", { name: "Forensic Log" }).click();
const downloadPromise = page.waitForEvent("download");
await page.getByRole("button", { name: /Download JSON evidence packet/ }).first().click();
const download = await downloadPromise;
const jsonPath = `${outDir}/voiceshield_evidence_sample.json`;
await download.saveAs(jsonPath);
const packet = JSON.parse(await (await import("node:fs/promises")).readFile(jsonPath, "utf8"));
if (!packet.incident?.audioSha256 || packet.incident.audioSha256.length !== 64) {
  console.error("forensic JSON missing SHA-256");
  failed++;
} else {
  console.log(`forensic-json: PASS hash=${packet.incident.audioSha256.slice(0, 12)}…`);
}
await page.screenshot({ path: `${outDir}/voiceshield_forensic_log.png` });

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
  JSON.stringify({ genuine, vocoder, replay, telephony, failed, errors }, null, 2),
);
if (failed) process.exit(1);
console.log("E2E demo checks passed");
