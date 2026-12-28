# VoiceShield

Real-time voice-clone and impersonation shield for the **Dubai Police DeepfakeX Challenge**  
Track: **Digital Identity Protection — Real-Time Voice-Clone & Impersonation Shield**

VoiceShield is a working prototype and public demo that analyzes real PCM audio — uploaded files, live microphone capture, or built-in call scenarios — and produces an explainable **0–100 impersonation risk score**. Scores come from deterministic signal processing, not hardcoded labels.

## The problem

UAE emergency lines (999 / 901), government service desks, and bank contact centres are exposed to:

- neural voice clones and real-time voice conversion
- replayed speakerphone audio
- social-engineering callers who sound like a known customer, relative, or official

A useful defense has to run on the call path, explain *why* a voice looks synthetic, and step up to an active liveness check before money or dispatch decisions move.

## Multi-layer architecture

```
SIP / WebRTC trunk
        │  RTP / Opus frames (copy)
        ▼
┌───────────────────┐
│  VoiceShield DSP  │  HF vocoder · YIN F0 · silence gate · chunk coherence
└─────────┬─────────┘
          ▼
   Risk 0–100 + confidence interval
          │
   ┌──────┼──────────────────┐
   ▼      ▼                  ▼
 ALLOW  STEP-UP           BLOCK & ESCALATE
 0–34   35–69             70–100
          │
          ▼
 Active phonetic challenge + latency timer
          │
          ▼
 SHA-256 forensic packet (PCM discarded)
```

The browser demo runs the same DSP engine used for judge scenarios. A production pilot would place an equivalent worker beside the session border controller or WebRTC gateway.

## DSP signals

Every metric is computed from the actual frames of the clip.

1. **High-frequency vocoder & spectral flatness**  
   Measures 3.5–8 kHz energy ratio, spectral flatness, harmonic regularity, telephony bandwidth cliffs, and room-comb ripple. Neural vocoders often leave a flat or over-energized high band; replay attacks leave periodic spectral notches.

2. **Pitch (F0) jitter & micro-prosody**  
   Frame-by-frame F0 is estimated with YIN. Natural vocal folds show cycle-scale jitter and contour variance. Over-smoothed synthetic contours collapse that micro-variation.

3. **Noise-floor & silence gating**  
   Inter-word regions are checked for exact digital zeros, collapsed noise floors, and brick-wall onset/offset gates typical of TTS and voice-conversion pipelines.

4. **Temporal & frame-boundary coherence**  
   Spectral flux, mid-vowel resets, and sample discontinuities expose synthesis chunk boundaries.

These four scores are fused into a calibrated risk value with a confidence interval derived from duration, voiced-frame count, and analysis coverage.

### Operational decision gate

| Score | Gate | Action |
| --- | --- | --- |
| 0–34 | `ALLOW` | Natural acoustic profile |
| 35–69 | `STEP-UP CHALLENGE` | Issue an active liveness challenge |
| 70–100 | `BLOCK & ESCALATE` | Hold the transaction and log a forensic alert |

## Built-in judge scenarios

`public/samples/` contains real WAV clips synthesized with a source-filter speech model:

| Clip | Intended acoustic profile |
| --- | --- |
| `genuine-human.wav` | Natural jitter, room-tone silence, harmonic speech |
| `vocoder-clone.wav` | Over-smoothed F0, HF vocoder buzz, digital silence gating, chunk resets |
| `speakerphone-replay.wav` | Comb-filtered loudspeaker replay with room resonance |
| `noisy-telephony.wav` | Band-limited genuine speech with line noise |

Clicking a scenario loads the WAV and runs the live analyzer. Judges can also upload WAV / MP3 / OGG / WebM or record 3–10 seconds from the microphone.

Regenerate clips and re-check gates:

```bash
npm run verify
```

## Active challenge-response protocol

When the gate is `STEP-UP CHALLENGE`, the operator issues a one-time English or Arabic phonetic prompt (digit reversal or short unpredictable phrase with a required pause). The caller must respond before the latency budget expires.

Judges without a microphone can simulate:

- **Real human response** — ~320 ms latency and a naturally jittered reply
- **Real-time clone pipeline** — ~950 ms conversion lag plus vocoder mismatch

A response passes only when latency is within 650 ms **and** the reply audio itself scores as live speech.

## Forensic audit log

Each analysis:

1. hashes the analyzed PCM buffer with SHA-256
2. stores the timestamped feature vector and gate verdict
3. can export a JSON evidence packet for Dubai Police or bank fraud review

The demo keeps the ledger in the browser session. The production design retains hashes and features, not raw caller audio.

## Bilingual operations UI

The header toggles English and Arabic. Arabic mode switches the document to RTL and uses IBM Plex Sans Arabic so Dubai Police operators can work in either language.

## UAE pilot deployment plan

1. **Phase 1** — Dubai Police 901 non-emergency desk and one partner-bank voice-authentication lane. Inline tap, <150 ms decision budget, zero PII retention.
2. **Phase 2** — 999 overflow and federal service centres. Arabic/English challenge packs and operator playbooks.
3. **Phase 3** — dialect coverage, red-team clone evaluations with telecom partners, and SOC integration for forensic export.

Latency budget on a 4–8 s window: frame the call, run the four DSP layers, emit the gate. No caller audio, transcript, or phone number is stored by the analyzer.

## Run locally

```bash
npm install
npm run verify
npm run dev
```

Production build:

```bash
npm run build
npm run preview
```

## Stack

- Vite + React + TypeScript
- In-browser Web Audio decode for uploads and microphone capture
- First-party FFT, YIN, WAV, and SHA-256 (Web Crypto)
- No API keys, no third-party inference, no hardcoded scenario scores
