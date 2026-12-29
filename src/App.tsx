import { useEffect, useMemo, useRef, useState } from "react";
import { decodeAudioBlob, fetchSample, playPcm } from "./audio/decode";
import {
  CLONE_LATENCY_MS,
  HUMAN_LATENCY_MS,
  LATENCY_PASS_MS,
  randomPrompt,
  type LivenessPrompt,
} from "./challenge";
import { analyzePcm } from "./dsp/analyze";
import { hashAudioBuffer } from "./dsp/hash";
import type { AnalysisResult, GateVerdict } from "./dsp/types";
import { analyzeWithModel, onModelLoadProgress, warmModel, type ModelVerdict } from "./model/analyze";
import { buildIncident, downloadPacket, type ForensicIncident } from "./forensics";
import { copy, type Lang } from "./i18n";
import "./index.css";

type Tab = "console" | "challenge" | "forensics" | "arch" | "bench";

interface SessionClip {
  samples: Float32Array;
  sampleRate: number;
  source: string;
  originalBytes?: ArrayBuffer;
  originalName?: string;
}

const SCENARIOS = [
  { id: "genuine-english", file: "/samples/genuine-english.wav", tone: "ok", title: "genuine", hint: "genuineHint" },
  { id: "genuine-arabic", file: "/samples/genuine-arabic.wav", tone: "ok", title: "vocoder", hint: "vocoderHint" },
  { id: "deepfake-english", file: "/samples/deepfake-english-mms.wav", tone: "bad", title: "replay", hint: "replayHint" },
  { id: "deepfake-arabic", file: "/samples/deepfake-arabic.wav", tone: "bad", title: "telephony", hint: "telephonyHint" },
  { id: "arabic-telephony", file: "/samples/genuine-arabic-telephony.wav", tone: "warn", title: "telephonyAr", hint: "telephonyArHint" },
] as const;

export default function App() {
  const [lang, setLang] = useState<Lang>("en");
  const [tab, setTab] = useState<Tab>("console");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [clip, setClip] = useState<SessionClip | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [hash, setHash] = useState<string>("");
  const [log, setLog] = useState<ForensicIncident[]>([]);
  const [prompt, setPrompt] = useState<LivenessPrompt | null>(null);
  const [challengeStarted, setChallengeStarted] = useState<number | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [challengeOutcome, setChallengeOutcome] = useState<string | null>(null);
  const [challengeCards, setChallengeCards] = useState<
    Partial<Record<"human" | "clone", { passed: boolean; risk: number; latencyMs: number; probability: number; runtime: string }>>
  >({});
  const [verdictMode, setVerdictMode] = useState<"precomputed" | "live" | null>(null);
  const [precomputed, setPrecomputed] = useState<Record<string, ModelVerdict> | null>(null);
  const [recording, setRecording] = useState(false);
  const [modelLoad, setModelLoad] = useState<{ loaded: number; total: number; ready: boolean; runtime: string }>({
    loaded: 0,
    total: 0,
    ready: false,
    runtime: "",
  });
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const fileRef = useRef<HTMLInputElement>(null);
  const t = copy[lang];

  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  }, [lang]);

  useEffect(() => {
    void fetch("/demo-verdicts.json")
      .then((response) => response.json())
      .then((body: { clips?: Record<string, ModelVerdict> }) => setPrecomputed(body.clips ?? null))
      .catch(() => setPrecomputed(null));
  }, []);

  useEffect(() => {
    onModelLoadProgress((loaded, total) => {
      setModelLoad((prev) => ({ ...prev, loaded, total, ready: false }));
    });
    void warmModel()
      .then((runtime) => setModelLoad((prev) => ({ ...prev, ready: true, runtime })))
      .catch((err: unknown) => setError(err instanceof Error ? err.message : t.decodeFail));
    return () => onModelLoadProgress(null);
  }, []);

  useEffect(() => {
    if (challengeStarted == null) return;
    const id = window.setInterval(() => setElapsed(Date.now() - challengeStarted), 50);
    return () => window.clearInterval(id);
  }, [challengeStarted]);

  async function runAnalysis(next: SessionClip, cached?: ModelVerdict) {
    setBusy(true);
    setError(null);
    setChallengeOutcome(null);
    try {
      const analysis = cached
        ? mergeVerdict(next.samples, next.sampleRate, cached)
        : await scoreClip(next.samples, next.sampleRate, next.originalBytes && next.originalName
          ? { bytes: next.originalBytes, name: next.originalName }
          : undefined);
      const digest = await hashAudioBuffer(next.samples, next.sampleRate);
      setClip(next);
      setResult(analysis);
      setHash(digest);
      setVerdictMode(cached ? "precomputed" : "live");
      const incident = buildIncident({ source: next.source, audioSha256: digest, result: analysis });
      setLog((prev) => [incident, ...prev]);
      if (analysis.gate === "STEP-UP CHALLENGE") {
        issueChallenge();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : t.decodeFail);
    } finally {
      setBusy(false);
    }
  }

  async function loadScenario(file: string, source: string) {
    setBusy(true);
    try {
      const decoded = await fetchSample(file);
      const name = file.split("/").pop() ?? "clip.wav";
      let cached = precomputed?.[name];
      if (!cached) {
        try {
          const response = await fetch("/demo-verdicts.json");
          const body = (await response.json()) as { clips?: Record<string, ModelVerdict> };
          if (body.clips) {
            setPrecomputed(body.clips);
            cached = body.clips[name];
          }
        } catch {
          cached = undefined;
        }
      }
      await runAnalysis(
        {
          samples: decoded.samples,
          sampleRate: decoded.sampleRate,
          source,
          originalBytes: decoded.rawBytes,
          originalName: name,
        },
        cached ? { ...cached, runtime: t.precomputedLabel, latency_ms: 0 } : undefined,
      );
    } catch {
      setError(t.decodeFail);
      setBusy(false);
    }
  }

  async function rerunLive() {
    if (!clip) return;
    await runAnalysis(clip);
  }

  async function onFiles(files: FileList | null) {
    const file = files?.[0];
    if (!file) return;
    try {
      const decoded = await decodeAudioBlob(file);
      await runAnalysis({
        samples: decoded.samples,
        sampleRate: decoded.sampleRate,
        source: file.name,
        originalBytes: decoded.rawBytes,
        originalName: file.name,
      });
    } catch {
      setError(t.decodeFail);
    }
  }

  async function toggleRecord(kind: "clip" | "challenge") {
    if (recording) {
      recorderRef.current?.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size) chunksRef.current.push(ev.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((tr) => tr.stop());
        setRecording(false);
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        try {
          const decoded = await decodeAudioBlob(blob);
          if (kind === "clip") {
            await runAnalysis({
              samples: decoded.samples,
              sampleRate: decoded.sampleRate,
              source: "live-microphone",
            });
          } else {
            await finishChallenge(decoded.samples, decoded.sampleRate, Date.now() - (challengeStarted ?? Date.now()));
          }
        } catch {
          setError(t.decodeFail);
        }
      };
      recorderRef.current = recorder;
      recorder.start();
      setRecording(true);
      if (kind === "challenge" && challengeStarted == null) setChallengeStarted(Date.now());
    } catch {
      setError(t.micDenied);
    }
  }

  function issueChallenge() {
    setPrompt(randomPrompt(lang));
    setChallengeStarted(Date.now());
    setElapsed(0);
    setChallengeOutcome(null);
  }

  async function simulateChallenge(kind: "human" | "clone") {
    const latency = kind === "human" ? HUMAN_LATENCY_MS : CLONE_LATENCY_MS;
    setChallengeStarted(Date.now() - latency);
    setElapsed(latency);
    const file = kind === "human" ? "/samples/challenge-human.wav" : "/samples/challenge-clone.wav";
    const decoded = await fetchSample(file);
    const name = file.split("/").pop() ?? "clip.wav";
    let cached = precomputed?.[name];
    if (!cached) {
      try {
        const response = await fetch("/demo-verdicts.json");
        const body = (await response.json()) as { clips?: Record<string, ModelVerdict> };
        if (body.clips) {
          setPrecomputed(body.clips);
          cached = body.clips[name];
        }
      } catch {
        cached = undefined;
      }
    }
    await finishChallenge(
      decoded.samples,
      decoded.sampleRate,
      latency,
      kind,
      cached ? { ...cached, runtime: t.precomputedLabel, latency_ms: 0 } : undefined,
    );
  }

  async function finishChallenge(
    samples: Float32Array,
    sampleRate: number,
    latencyMs: number,
    simulated?: "human" | "clone",
    cached?: ModelVerdict,
  ) {
    setBusy(true);
    try {
      const analysis = cached ? mergeVerdict(samples, sampleRate, cached) : await scoreClip(samples, sampleRate);
      const digest = await hashAudioBuffer(samples, sampleRate);
      const passed = latencyMs <= LATENCY_PASS_MS && analysis.riskScore < 50;
      const gateVerdict: GateVerdict = passed ? "ALLOW" : "BLOCK & ESCALATE";
      setChallengeOutcome(passed ? t.passed : t.failed);
      setVerdictMode(cached ? "precomputed" : "live");
      if (simulated) {
        setChallengeCards((prev) => ({
          ...prev,
          [simulated]: {
            passed,
            risk: analysis.riskScore,
            latencyMs: Math.round(latencyMs),
            probability: analysis.spoofProbability ?? 0,
            runtime: analysis.modelRuntime ?? "",
          },
        }));
      }
      setClip({ samples, sampleRate, source: simulated ? `challenge-${simulated}` : "challenge-microphone" });
      setResult(analysis);
      setHash(digest);
      const incident = buildIncident({
        source: simulated ? `challenge-${simulated}` : "challenge-microphone",
        audioSha256: digest,
        result: analysis,
        gate: gateVerdict,
        challenge: {
          promptId: prompt?.id ?? "manual",
          prompt: prompt?.text ?? "",
          latencyMs: Math.round(latencyMs),
          responseRisk: analysis.riskScore,
          passed,
        },
      });
      setLog((prev) => [incident, ...prev]);
      setChallengeStarted(null);
    } finally {
      setBusy(false);
    }
  }

  const signalTitles = useMemo(
    () => ({
      "hf-vocoder": t.hfTitle,
      "pitch-jitter": t.pitchTitle,
      "silence-gating": t.silenceTitle,
      "temporal-coherence": t.temporalTitle,
    }),
    [t],
  );

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="mark" aria-hidden="true" />
          <div>
            <div className="brand-name">{t.product}</div>
            <div className="brand-sub">{t.tagline}</div>
          </div>
        </div>
        <div className="top-meta">
          <span className="pill live">{verdictMode === "precomputed" ? t.precomputedPill : t.live}</span>
          <span className="pill">{t.challenge}</span>
          <button className="lang" onClick={() => setLang(lang === "en" ? "ar" : "en")}>
            {t.langToggle}
          </button>
        </div>
      </header>

      <nav className="tabs">
        {(
          [
            ["console", t.tabConsole],
            ["challenge", t.tabChallenge],
            ["forensics", t.tabForensics],
            ["arch", t.tabArch],
            ["bench", t.tabBench],
          ] as const
        ).map(([id, label]) => (
          <button key={id} className={tab === id ? "tab active" : "tab"} onClick={() => setTab(id)}>
            {label}
          </button>
        ))}
      </nav>

      {error && <div className="banner error">{error}</div>}
      {!modelLoad.ready && (
        <div className="banner load-banner">
          <div>
            {t.loadingModel}
            {modelLoad.total > 0 ? ` ${Math.min(100, Math.round((modelLoad.loaded / modelLoad.total) * 100))}%` : ""}
          </div>
          <div className="load-track" aria-hidden="true">
            <div
              className="load-fill"
              style={{ width: `${modelLoad.total > 0 ? Math.min(100, (modelLoad.loaded / modelLoad.total) * 100) : 8}%` }}
            />
          </div>
        </div>
      )}
      {busy && <div className="banner">{t.analyzing}</div>}

      {tab === "console" && (
        <main className="grid">
          <section className="panel">
            <h2>{t.scenarios}</h2>
            <div className="scenario-grid">
              {SCENARIOS.map((s) => (
                <button
                  key={s.id}
                  className={`scenario ${s.tone}`}
                  onClick={() => loadScenario(s.file, t[s.title])}
                >
                  <strong>{t[s.title]}</strong>
                  <span>{t[s.hint]}</span>
                </button>
              ))}
            </div>

            <div
              className="drop"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                void onFiles(e.dataTransfer.files);
              }}
              onClick={() => fileRef.current?.click()}
            >
              {t.upload}
              <input
                ref={fileRef}
                type="file"
                accept="audio/wav,audio/mpeg,audio/ogg,audio/webm,audio/*"
                hidden
                onChange={(e) => void onFiles(e.target.files)}
              />
            </div>

            <div className="row">
              <button className="btn" onClick={() => void toggleRecord("clip")}>
                {recording ? t.stop : t.record}
              </button>
              {clip && (
                <button className="btn ghost" onClick={() => playPcm(clip.samples, clip.sampleRate)}>
                  {t.play}
                </button>
              )}
              {clip && verdictMode === "precomputed" && (
                <button className="btn" onClick={() => void rerunLive()}>
                  {t.rerunLive}
                </button>
              )}
            </div>

            <h3>{t.waveform}</h3>
            <WaveformCanvas peaks={result?.waveformPeaks ?? null} />
            <h3>{t.spectrogram}</h3>
            <SpectrogramCanvas frames={result?.spectrogram ?? null} />
            {!result && <p className="muted">{t.idle}</p>}
          </section>

          <aside className="panel side">
            <RiskGauge score={result?.riskScore ?? 0} gate={result?.gate} label={t.risk} />
            {result && verdictMode === "precomputed" && (
              <p className="banner">{t.precomputedLabel}</p>
            )}
            {result && (
              <>
                <div className={`gate ${gateClass(result.gate)}`}>
                  {gateLabel(result.gate, t)}
                </div>
                <p className="hint">{gateHint(result.gate, t)}</p>
                <div className="model-card">
                  <div className="muted">{t.modelVerdict}</div>
                  <strong>{result.modelId}</strong>
                  <div className="meta-row">
                    <span>
                      {t.spoofProbability}: {((result.spoofProbability ?? 0) * 100).toFixed(1)}%
                    </span>
                    <span>{result.modelRuntime}</span>
                  </div>
                  <div className="meta-row">
                    <span>
                      {t.aggregation}: {result.aggregation}
                    </span>
                    <span>
                      {t.windows}: {result.windows?.length ?? 0}
                    </span>
                  </div>
                  <div className="timeline" aria-label={t.windowTimeline}>
                    {(result.windows ?? []).map((window) => (
                      <div key={`${window.start_sec}-${window.end_sec}`} className="timeline-row">
                        <span>
                          {window.start_sec.toFixed(1)}–{window.end_sec.toFixed(1)}s
                        </span>
                        <div className="bar">
                          <i style={{ width: `${Math.round(window.spoof_probability * 100)}%` }} />
                        </div>
                        <span>{(window.spoof_probability * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </div>
                <div className="meta-row">
                  <span>
                    {t.latency}: {verdictMode === "precomputed" ? t.precomputedShort : `${result.analysisMs.toFixed(0)} ${t.ms}`}
                  </span>
                  <span className="mono">{hash.slice(0, 16)}…</span>
                </div>
                {result.gate === "STEP-UP CHALLENGE" && (
                  <button className="btn" onClick={() => setTab("challenge")}>
                    {t.openChallenge}
                  </button>
                )}
              </>
            )}
            <div className="signals">
              {result && <p className="muted">{t.dspSecondary}</p>}
              {result?.signals.map((signal) => (
                <article key={signal.id} className="signal">
                  <div className="signal-head">
                    <strong>{signalTitles[signal.id]}</strong>
                    <span>{signal.score}</span>
                  </div>
                  <div className="bar">
                    <i style={{ width: `${signal.score}%` }} />
                  </div>
                  <p>{signal.summary}</p>
                  <dl>
                    {Object.entries(signal.metrics)
                      .slice(0, 6)
                      .map(([k, v]) => (
                        <div key={k}>
                          <dt>{k}</dt>
                          <dd>{v}</dd>
                        </div>
                      ))}
                  </dl>
                </article>
              ))}
            </div>
          </aside>
        </main>
      )}

      {tab === "challenge" && (
        <main className="panel wide">
          <h2>{t.challengeTitle}</h2>
          <p className="muted">{t.challengeLead}</p>
          {!result && <p>{t.needStep}</p>}
          <div className="row">
            <button className="btn" onClick={issueChallenge}>
              {t.issue}
            </button>
          </div>
          {prompt && (
            <div className="prompt-card">
              <div className="muted">{t.promptLabel}</div>
              <div className="prompt-text">{prompt.text}</div>
              <div className="muted">{prompt.expectedHint}</div>
            </div>
          )}
          <div className="timer">
            {t.timer}: {challengeStarted != null ? `${elapsed} ${t.ms}` : "—"}
            {challengeStarted != null && <span className="muted"> · {t.waiting}</span>}
          </div>
          <div className="row wrap">
            <button className="btn" onClick={() => void toggleRecord("challenge")}>
              {recording ? t.stop : t.liveRespond}
            </button>
            <button className="btn ghost" onClick={() => void simulateChallenge("human")}>
              {t.simHuman}
            </button>
            <button className="btn danger" onClick={() => void simulateChallenge("clone")}>
              {t.simClone}
            </button>
          </div>
          {challengeOutcome && (
            <div className={`banner ${challengeOutcome === t.passed ? "ok" : "error"}`}>{challengeOutcome}</div>
          )}
          {clip && verdictMode === "precomputed" && tab === "challenge" && (
            <button className="btn" onClick={() => void rerunLive()}>
              {t.rerunLive}
            </button>
          )}
          {verdictMode === "precomputed" && (challengeCards.human || challengeCards.clone) && (
            <p className="banner">{t.precomputedLabel}</p>
          )}
          <div className="challenge-outcomes">
            {(["human", "clone"] as const).map((kind) => {
              const card = challengeCards[kind];
              if (!card) return null;
              return (
                <article key={kind} className={`banner ${card.passed ? "ok" : "error"}`}>
                  <strong>{kind === "human" ? t.simHuman : t.simClone}</strong>
                  <div>{card.passed ? t.passed : t.failed}</div>
                  <div>
                    {t.risk}: {card.risk} · {t.spoofProbability}: {(card.probability * 100).toFixed(1)}% · {card.latencyMs} {t.ms}
                  </div>
                  <div className="muted">{kind === "human" ? t.humanClipNote : t.cloneClipNote}</div>
                </article>
              );
            })}
          </div>
          {result && (
            <div className="challenge-result">
              <RiskGauge score={result.riskScore} gate={result.gate} label={t.risk} />
              <WaveformCanvas peaks={result.waveformPeaks} />
              <SpectrogramCanvas frames={result.spectrogram} />
            </div>
          )}
        </main>
      )}

      {tab === "forensics" && (
        <main className="panel wide">
          <h2>{t.forensicTitle}</h2>
          <p className="muted">{t.forensicLead}</p>
          {log.length === 0 && <p>{t.emptyLog}</p>}
          <div className="log">
            {log.map((incident) => (
              <article key={incident.incidentId} className="incident">
                <div className="signal-head">
                  <strong>{incident.incidentId}</strong>
                  <span className={`gate ${gateClass(incident.gate)}`}>{gateLabel(incident.gate, t)}</span>
                </div>
                <div className="meta-row">
                  <span>
                    {t.source}: {incident.source}
                  </span>
                  <span>
                    {t.risk}: {incident.riskScore}
                  </span>
                </div>
                <div className="mono hash">
                  {t.hash}: {incident.audioSha256}
                </div>
                <div className="muted">{incident.timestamp}</div>
                <button className="btn ghost" onClick={() => downloadPacket(incident)}>
                  {t.download}
                </button>
              </article>
            ))}
          </div>
        </main>
      )}

      {tab === "arch" && (
        <main className="panel wide">
          <h2>{t.archTitle}</h2>
          <p className="muted">{t.archLead}</p>
          <div className="arch-grid">
            {[
              [t.arch1, t.arch1d],
              [t.arch2, t.arch2d],
              [t.arch3, t.arch3d],
              [t.arch4, t.arch4d],
            ].map(([title, body]) => (
              <article key={title} className="arch-card">
                <h3>{title}</h3>
                <p>{body}</p>
              </article>
            ))}
          </div>
          <h3>{t.uae}</h3>
          <p>{t.uaeBody}</p>
          <p className="muted">{t.retention}</p>
        </main>
      )}

      {tab === "bench" && (
        <main className="panel wide">
          <h2>{t.benchTitle}</h2>
          <p className="muted">{t.benchLead}</p>
          <BenchmarkPanel />
        </main>
      )}
    </div>
  );
}

function BenchmarkPanel() {
  const [data, setData] = useState<null | {
    model: string;
    thresholds: { step_up: number; block: number };
    rows: Array<Record<string, string | number>>;
    notes: string[];
  }>(null);
  useEffect(() => {
    void fetch("/benchmarks.json")
      .then((response) => response.json())
      .then(setData)
      .catch(() => setData(null));
  }, []);
  if (!data) return <p>Benchmark file missing.</p>;
  return (
    <div>
      <p>
        {data.model}. Step-up {data.thresholds.step_up}, block {data.thresholds.block}.
      </p>
      <div className="bench-wrap">
        <table className="bench">
          <thead>
            <tr>
              <th>Condition</th>
              <th>Model</th>
              <th>N</th>
              <th>EER</th>
              <th>AUC</th>
              <th>Acc step-up</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1 step-up</th>
              <th>FPR step-up</th>
            </tr>
          </thead>
          <tbody>
            {data.rows.map((row) => (
              <tr key={`${row.condition}-${row.model}`}>
                <td>{row.condition}</td>
                <td>{row.model}</td>
                <td>{row.n}</td>
                <td>{row.eer}</td>
                <td>{row.auc}</td>
                <td>{row.acc}</td>
                <td>{row.precision}</td>
                <td>{row.recall}</td>
                <td>{row.f1}</td>
                <td>{row.fpr}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ul>
        {data.notes.map((note) => (
          <li key={note}>{note}</li>
        ))}
      </ul>
    </div>
  );
}

function mergeVerdict(samples: Float32Array, sampleRate: number, model: ModelVerdict): AnalysisResult {
  const dsp = analyzePcm(samples, sampleRate);
  return {
    ...dsp,
    riskScore: model.risk_score,
    gate: model.gate,
    analysisMs: model.latency_ms,
    modelId: model.model_id,
    modelRuntime: model.runtime,
    spoofProbability: model.spoof_probability,
    windows: model.windows,
    aggregation: model.aggregation,
    dspRiskScore: dsp.riskScore,
    featureVector: {
      ...dsp.featureVector,
      spoofProbability: Number(model.spoof_probability.toFixed(6)),
      modelRisk: model.risk_score,
      dspRisk: dsp.riskScore,
    },
  };
}

async function scoreClip(
  samples: Float32Array,
  sampleRate: number,
  original?: { bytes: ArrayBuffer; name: string },
): Promise<AnalysisResult> {
  const dsp = analyzePcm(samples, sampleRate);
  const model: ModelVerdict = await analyzeWithModel(samples, sampleRate, original);
  return {
    ...dsp,
    riskScore: model.risk_score,
    gate: model.gate,
    analysisMs: model.latency_ms,
    modelId: model.model_id,
    modelRuntime: model.runtime,
    spoofProbability: model.spoof_probability,
    windows: model.windows,
    aggregation: model.aggregation,
    dspRiskScore: dsp.riskScore,
    featureVector: {
      ...dsp.featureVector,
      spoofProbability: Number(model.spoof_probability.toFixed(6)),
      modelRisk: model.risk_score,
      dspRisk: dsp.riskScore,
    },
  };
}

function gateClass(gate: GateVerdict): string {
  if (gate === "ALLOW") return "allow";
  if (gate === "STEP-UP CHALLENGE") return "step";
  return "block";
}

function gateLabel(gate: GateVerdict, t: (typeof copy)[Lang]): string {
  if (gate === "ALLOW") return t.gateAllow;
  if (gate === "STEP-UP CHALLENGE") return t.gateStep;
  return t.gateBlock;
}

function gateHint(gate: GateVerdict, t: (typeof copy)[Lang]): string {
  if (gate === "ALLOW") return t.allowHint;
  if (gate === "STEP-UP CHALLENGE") return t.stepHint;
  return t.blockHint;
}

function WaveformCanvas({ peaks }: { peaks: Float32Array | null }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#07110d";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#134e3a";
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
    if (!peaks) return;
    ctx.fillStyle = "#34d399";
    const bw = w / peaks.length;
    for (let i = 0; i < peaks.length; i++) {
      const amp = peaks[i] * (h * 0.46);
      ctx.fillRect(i * bw, h / 2 - amp, Math.max(1, bw - 0.4), amp * 2);
    }
  }, [peaks]);
  return <canvas ref={ref} className="viz" width={920} height={140} />;
}

function SpectrogramCanvas({ frames }: { frames: Float32Array[] | null }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#050b09";
    ctx.fillRect(0, 0, w, h);
    if (!frames?.length) return;
    const cols = frames.length;
    const rows = frames[0].length;
    let peak = 1e-9;
    for (const frame of frames) {
      for (let i = 0; i < frame.length; i++) peak = Math.max(peak, frame[i]);
    }
    const img = ctx.createImageData(w, h);
    for (let x = 0; x < w; x++) {
      const frame = frames[Math.min(cols - 1, Math.floor((x / w) * cols))];
      for (let y = 0; y < h; y++) {
        const bin = Math.min(rows - 1, Math.floor(((h - 1 - y) / h) * rows));
        const db = 20 * Math.log10(frame[bin] / peak + 1e-8);
        const t = Math.max(0, Math.min(1, (db + 72) / 72));
        const [r, g, b] = specColor(t);
        const idx = (y * w + x) * 4;
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = b;
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [frames]);
  return <canvas ref={ref} className="viz" width={920} height={180} />;
}

function specColor(t: number): [number, number, number] {
  const stops: Array<[number, number, number, number]> = [
    [0, 3, 10, 8],
    [0.28, 6, 48, 36],
    [0.55, 16, 120, 88],
    [0.78, 52, 211, 153],
    [1, 236, 253, 245],
  ];
  let i = 0;
  while (i < stops.length - 2 && t > stops[i + 1][0]) i++;
  const a = stops[i];
  const b = stops[i + 1];
  const u = (t - a[0]) / (b[0] - a[0] || 1);
  return [
    Math.round(a[1] + (b[1] - a[1]) * u),
    Math.round(a[2] + (b[2] - a[2]) * u),
    Math.round(a[3] + (b[3] - a[3]) * u),
  ];
}

function RiskGauge({ score, gate, label }: { score: number; gate?: GateVerdict; label: string }) {
  const color = gate === "BLOCK & ESCALATE" ? "#f87171" : gate === "STEP-UP CHALLENGE" ? "#fbbf24" : "#34d399";
  const start = Math.PI;
  const end = 0;
  const angle = start + (end - start) * (score / 100);
  const nx = 100 + 58 * Math.cos(angle);
  const ny = 108 - 58 * Math.sin(angle);
  return (
    <div className="gauge">
      <svg viewBox="0 0 200 130">
        <path d="M22 108 A78 78 0 0 1 178 108" fill="none" stroke="#16352b" strokeWidth="14" />
        <path
          d="M22 108 A78 78 0 0 1 178 108"
          fill="none"
          stroke={color}
          strokeWidth="14"
          strokeDasharray={`${(score / 100) * 245} 245`}
        />
        <line x1="100" y1="108" x2={nx} y2={ny} stroke="#ecfdf5" strokeWidth="3" />
        <circle cx="100" cy="108" r="4" fill="#ecfdf5" />
        <text x="100" y="92" textAnchor="middle" fill="#ecfdf5" fontSize="28" fontWeight="700">
          {score}
        </text>
      </svg>
      <div className="gauge-label">{label}</div>
    </div>
  );
}
