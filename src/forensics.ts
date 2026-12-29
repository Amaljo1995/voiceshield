import type { AnalysisResult, GateVerdict } from "./dsp/types";

export interface ForensicIncident {
  incidentId: string;
  timestamp: string;
  source: string;
  audioSha256: string;
  sampleRate: number;
  durationSec: number;
  riskScore: number;
  confidence: number;
  confidenceInterval: [number, number];
  gate: GateVerdict;
  featureVector: Record<string, number>;
  modelId?: string;
  modelRuntime?: string;
  spoofProbability?: number;
  windows?: AnalysisResult["windows"];
  challenge?: {
    promptId: string;
    prompt: string;
    latencyMs: number;
    responseRisk: number;
    passed: boolean;
  };
  retention: string;
}

export function newIncidentId(): string {
  return `VS-${new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 14)}-${Math.random().toString(36).slice(2, 6).toUpperCase()}`;
}

export function buildIncident(args: {
  source: string;
  audioSha256: string;
  result: AnalysisResult;
  gate?: GateVerdict;
  challenge?: ForensicIncident["challenge"];
}): ForensicIncident {
  return {
    incidentId: newIncidentId(),
    timestamp: new Date().toISOString(),
    source: args.source,
    audioSha256: args.audioSha256,
    sampleRate: args.result.sampleRate,
    durationSec: Number(args.result.durationSec.toFixed(3)),
    riskScore: args.result.riskScore,
    confidence: args.result.confidence,
    confidenceInterval: args.result.confidenceInterval,
    gate: args.gate ?? args.result.gate,
    featureVector: args.result.featureVector,
    modelId: args.result.modelId,
    modelRuntime: args.result.modelRuntime,
    spoofProbability: args.result.spoofProbability,
    windows: args.result.windows,
    challenge: args.challenge,
    retention: "PCM discarded after analysis; hash and feature vector retained in the session ledger.",
  };
}

export function downloadPacket(incident: ForensicIncident): void {
  const packet = {
    product: "VoiceShield",
    version: "1.0.0",
    authorityContext: "Dubai Police DeepfakeX Challenge — Digital Identity Protection",
    generatedAt: new Date().toISOString(),
    incident,
    chainOfCustody: {
      hashAlgorithm: "SHA-256",
      hashedMaterial: "sampleRate + sampleCount + IEEE-754 PCM frames",
      tamperEvidence: "Any change to the analyzed buffer or feature vector changes the packet contents.",
    },
  };
  const blob = new Blob([JSON.stringify(packet, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${incident.incidentId}-voiceshield-evidence.json`;
  a.click();
  URL.revokeObjectURL(url);
}
