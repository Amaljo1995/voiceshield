import { chromium } from "playwright";
import { mkdirSync, writeFileSync } from "node:fs";

const base = process.env.VOICESHIELD_URL ?? "http://127.0.0.1:8090";
const outDir = "/opt/cursor/artifacts";
mkdirSync(outDir, { recursive: true });

const browser = await chromium.launch({
  channel: "chrome",
  args: ["--autoplay-policy=no-user-gesture-required"],
});
const context = await browser.newContext({ viewport: { width: 1440, height: 1100 } });
const page = await context.newPage();
const errors = [];
page.on("pageerror", (err) => errors.push(String(err)));
page.on("console", (msg) => {
  if (msg.type() === "error") errors.push(msg.text());
});
page.on("response", (response) => {
  if (response.status() === 404) errors.push(`404 ${response.url()}`);
});

const pageStarted = Date.now();
await page.goto(base, { waitUntil: "domcontentloaded" });
await page.getByText("VoiceShield").first().waitFor();
const consoleReadyMs = Date.now() - pageStarted;

async function scenario(label) {
  await page.getByRole("button", { name: "Live Console" }).click();
  const before = ((await page.locator(".side .mono").textContent({ timeout: 500 }).catch(() => "")) ?? "").trim();
  const clicked = Date.now();
  await page.getByRole("button", { name: new RegExp(label) }).click();
  await page.waitForFunction(
    (previous) => {
      const hash = document.querySelector(".side .mono")?.textContent?.trim() ?? "";
      const gate = document.querySelector(".side .gate")?.textContent?.trim() ?? "";
      return Boolean(gate && hash && hash !== previous);
    },
    before,
    { timeout: 15000 },
  );
  const gate = ((await page.locator(".side .gate").textContent()) ?? "").trim();
  const banner = ((await page.locator(".side .banner").textContent().catch(() => "")) ?? "").trim();
  const model = ((await page.locator(".model-card strong").textContent()) ?? "").trim();
  const spoof = ((await page.locator(".model-card").textContent()) ?? "").trim();
  return {
    label,
    gate,
    banner,
    model,
    spoof,
    clickToVerdictMs: Date.now() - clicked,
    pageToVerdictMs: Date.now() - pageStarted,
  };
}

const englishFake = await scenario("English deepfake");
await page.screenshot({ path: `${outDir}/voiceshield_polish_english_block.png`, fullPage: true });
const genuine = await scenario("Genuine English");
const arabicFake = await scenario("Arabic deepfake");
const telephony = await scenario("Arabic telephony");
await page.screenshot({ path: `${outDir}/voiceshield_polish_telephony.png`, fullPage: true });

await page.getByRole("button", { name: "Challenge Gate", exact: true }).click();
await page.getByRole("button", { name: /Simulate genuine caller/ }).click();
await page.getByText("Liveness passed").first().waitFor({ timeout: 15000 });
await page.getByRole("button", { name: /Simulate clone pipeline/ }).click();
await page.getByText("Liveness failed").first().waitFor({ timeout: 15000 });
const challengeText = (await page.locator(".challenge-outcomes").textContent()) ?? "";
await page.screenshot({ path: `${outDir}/voiceshield_polish_challenge.png`, fullPage: true });

await page.getByRole("button", { name: "Model & Benchmarks" }).click();
await page.getByText("Arabic LOGO, MMS held out, telephony").waitFor({ timeout: 10000 });
const benchText = (await page.locator(".bench").textContent()) ?? "";
await page.screenshot({ path: `${outDir}/voiceshield_polish_benchmarks.png`, fullPage: true });

await page.getByRole("button", { name: "Live Console" }).click();
await page.getByRole("button", { name: /English deepfake/ }).click();
await page.getByRole("button", { name: "Re-run live in the browser" }).waitFor();

const uploadStarted = Date.now();
await page.locator('input[type="file"]').setInputFiles("/agent/repos/tmp-7a1dd07556f98416/public/samples/genuine-english.wav");
await page.getByText("Running the anti-spoofing model").waitFor({ timeout: 10000 });
await page.locator(".side .gate").waitFor({ timeout: 120000 });
const uploadGate = ((await page.locator(".side .gate").textContent()) ?? "").trim();
const uploadRuntime = ((await page.locator(".model-card").textContent()) ?? "").trim();
const uploadMs = Date.now() - uploadStarted;

let failed = 0;
function check(name, ok, detail) {
  console.log(`${name}: ${ok ? "PASS" : "FAIL"} ${detail}`);
  if (!ok) failed++;
}

check("english-deepfake", englishFake.gate === "BLOCK & ESCALATE" && englishFake.banner.includes("precomputed by the same model, hash b12b5a94") && englishFake.model.includes("voiceshield-dubai-interp-a0.75"), JSON.stringify(englishFake));
check("genuine-english", genuine.gate === "ALLOW", genuine.gate);
check("arabic-deepfake", arabicFake.gate === "BLOCK & ESCALATE", arabicFake.gate);
check("arabic-telephony", telephony.gate === "STEP-UP CHALLENGE", telephony.gate);
check("challenge-both", challengeText.includes("Liveness passed") && challengeText.includes("Liveness failed") && challengeText.includes("950"), challengeText.slice(0, 400));
check("benchmarks-logo", benchText.includes("0.2025") && benchText.includes("0.1025"), "logo rows present");
check("upload-live", uploadGate === "ALLOW" && !uploadRuntime.includes("precomputed"), `${uploadGate} ${uploadMs}ms`);
const unexpected = errors.filter((item) => item.startsWith("404 ") && !item.includes("/api/v1/health"));
const otherErrors = errors.filter((item) => !item.startsWith("404 ") && !item.includes("404 (File not found)"));
check("page-errors", unexpected.length === 0 && otherErrors.length === 0, [...unexpected, ...otherErrors].join(" | "));

await browser.close();
const summary = {
  base,
  consoleReadyMs,
  englishFake,
  genuine,
  arabicFake,
  telephony,
  challengeText,
  uploadGate,
  uploadMs,
  uploadRuntime,
  failed,
  errors,
};
writeFileSync(`${outDir}/voiceshield_polish_e2e.json`, JSON.stringify(summary, null, 2));
writeFileSync("/agent/repos/tmp-7a1dd07556f98416/benchmarks/results/demo_first_verdict.json", JSON.stringify({
  measured_on: "this VM, static host http://127.0.0.1:8090, fresh browser context",
  path: "built-in sample, precomputed verdict",
  clip: "English deepfake",
  cold_page_to_console_ms: consoleReadyMs,
  cold_click_to_verdict_ms: englishFake.clickToVerdictMs,
  cold_page_to_verdict_ms: englishFake.pageToVerdictMs,
  gate: englishFake.gate,
  label: englishFake.banner,
  upload_live_ms: uploadMs,
  upload_gate: uploadGate,
  note: "Built-in verdicts do not wait for the 189422508-byte model download. Upload scoring waits for the live model. Localhost static hosting is faster than a published network download.",
}, null, 2));
if (failed) process.exit(1);
console.log("E2E demo checks passed");
