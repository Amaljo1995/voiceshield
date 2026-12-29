# VoiceShield

Real-time voice-clone and impersonation shield for the **Dubai Police DeepfakeX Challenge**  
Track: **Digital Identity Protection — Real-Time Voice-Clone & Impersonation Shield**

VoiceShield scores a call with a pretrained neural anti-spoofing model. The gate is the model's spoof probability. The earlier spectral, pitch, silence, and coherence traces stay on screen only as secondary explainability.

## The problem

UAE emergency lines (999 / 901), government service desks, and bank contact centres are exposed to neural voice clones, replayed audio, and social-engineering callers. A useful defense has to score the audio that actually arrived, say which model produced the score, and step up to a liveness check before a transaction moves.

## Decision path

```
microphone / upload / scenario WAV
        │
        ▼
 resample to 16 kHz mono
        │
        ▼
 4.0 s windows, 2.0 s hop
        │
        ▼
 HuBERT anti-spoofing model
 spoof probability per window
        │
        ▼
 max window probability → risk 0–100
        │
   ┌────┼──────────────────┐
   ▼    ▼                  ▼
 ALLOW  STEP-UP         BLOCK & ESCALATE
 <0.35  0.35–0.70       ≥0.70
        │
        ▼
 phonetic challenge + latency timer
        │
        ▼
 SHA-256 forensic packet (PCM discarded)
```

`POST /api/v1/analyze` is the local inference service. The published static host cannot run Python, so the same ONNX checkpoint runs in the browser with ONNX Runtime Web. Both paths use the same windowing, aggregation, and gate.

## Model card

| Field | Value |
| --- | --- |
| Model | `Tamarillo/voice-deepfake-guard-small-en` |
| Revision | `97caf940337b93f81dbcbf7370cc14b7c6141593` |
| Checkpoint | `onnx/model_fp16.onnx` |
| SHA-256 | `c8639f5d54f49a32676626fe99de10867740457ccf409457e5e355e644e03b62` |
| Source | https://huggingface.co/Tamarillo/voice-deepfake-guard-small-en |
| Upstream backbone | `facebook/hubert-base-ls960` |
| Licence | Apache-2.0 |
| Parameters | 94,568,207 counted from the FP16 ONNX initializers |
| Input | 16 kHz mono waveform, zero-mean / unit-variance |
| Labels | index 0 = spoof / fake, index 1 = bona fide / real |
| Runtime here | ONNX Runtime CPU locally; ONNX Runtime Web in the published app |

This checkpoint was chosen after loading and scoring three runnable candidates on the same balanced public subsets:

- `SpeechAntiSpoofingBenchmarks/AASIST-L` (MIT, 85,306 PyTorch parameters, official `clovaai/aasist` ASVspoof 2019 LA weights). Strong on ASVspoof 2019 LA, near chance on In-the-Wild.
- `Tamarillo/voice-deepfake-guard-tiny-en` (Apache-2.0, 23.7M). Better than AASIST-L on In-the-Wild, weaker than the small HuBERT model.
- `Tamarillo/voice-deepfake-guard-small-en` (Apache-2.0, 94.6M). Best measured In-the-Wild ranking of the three, and still CPU-feasible.

The selection numbers are in `benchmarks/results/model_selection.json`. They are not the official operating-point benchmark. The official run uses the sliding-window protocol the app actually serves, a separate calibration split, and a disjoint test split. See `benchmarks/README.md`.

No training was done. The only calibration is the gate cut: step-up at spoof probability 0.35 and block at 0.70, chosen on held-out clips so the displayed 0–100 risk keeps the previous 35 / 70 gate marks.

### Why this hosting trade-off

The published host serves the Vite build and cannot run PyTorch or the FastAPI process. The app therefore ships the FP16 ONNX export (189,426,531 bytes) and runs it in the browser. FP16 matched FP32 spoof probabilities within 0.004 on the selection clips. The weights are stored as a published asset because they exceed the static upload budget. Local and judge-machine runs use the Python service and the same ONNX file.

### Limitations

- The model card describes an English checkpoint. Arabic speech, Gulf accents, and code-switching were not in the measured sets. Expect domain shift on Dubai Police calls.
- Telephony codecs, 8 kHz handset audio, speakerphone playback, and heavy compression are outside the clean 16 kHz training condition. The noisy-telephony demo clip is synthetic and does not measure that shift.
- ASVspoof 2019 LA is not the model's training set. Measured error on that set is much higher than on In-the-Wild. A low score on a lab spoof is not guaranteed.
- In-the-Wild contains public-figure speech collected from the web. It is a generalization check, not a UAE call-centre corpus.
- Scores are window-level spoof probabilities, not a calibrated courtroom likelihood.
- The four built-in scenario WAVs are synthetic source-filter probes. They are wired through the model, and they are **not** evidence of accuracy.
- First browser load downloads the ONNX weights and the ONNX Runtime WASM binary. CPU latency is reported in the benchmark, not assumed from the model card.

## Secondary DSP signals

These four traces are still computed from the clip. They do not set the gate.

1. High-frequency vocoder and spectral flatness
2. Pitch jitter and micro-prosody
3. Noise-floor and silence gating
4. Temporal frame coherence

## Built-in scenarios

`public/samples/` contains synthetic WAVs:

| Clip | What it is |
| --- | --- |
| `genuine-human.wav` | Synthetic genuine-style probe |
| `vocoder-clone.wav` | Synthetic vocoder-like probe |
| `speakerphone-replay.wav` | Synthetic comb-filtered probe |
| `noisy-telephony.wav` | Synthetic band-limited probe |

The console sends each clip through the model and shows the model name, spoof probability, per-window timeline, and latency. Upload a real recording or use the microphone for a live check.

## Challenge, forensics, language

A `STEP-UP CHALLENGE` opens a one-time English or Arabic phonetic prompt. A response passes only when the latency is within 650 ms and the reply's model risk is below 50. Simulated replies are synthetic audio.

Each analysis hashes the PCM with SHA-256 and stores the model id, spoof probability, window scores, and gate. Raw audio is not kept in the session ledger.

The header toggles English and Arabic, including RTL layout.

## Run locally

```bash
npm install
python3 -m pip install -r requirements.txt
python3 scripts/fetch_model.py
npm run build
python3 -m uvicorn server.app:app --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080`. The page calls `POST /api/v1/analyze`. If that route is absent, the page loads the same ONNX file and scores in the browser.

```bash
python3 -m pytest -q
```

Reproduce the public-set benchmark:

```bash
python3 benchmarks/eval.py --download --out benchmarks/results
```

The download is the ASVspoof 2019 LA eval parquet set and the In-the-Wild parquet set, about 6.3 GB.

## Benchmark summary

Measured with the served sliding-window pipeline on balanced subsets. Full tables, confusion counts, and the reproduction command are in `benchmarks/README.md`.

| Dataset | Bonafide | Spoof | EER | AUC | Accuracy @ 0.35 | Precision @ 0.35 | Recall @ 0.35 | F1 @ 0.35 | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ASVspoof 2019 LA eval subset | 1,000 | 1,000 | 18.00% | 0.8855 | 82.80% | 96.86% | 67.80% | 79.76% | 0.386 / 0.925 s per s audio |
| In-the-Wild subset | 1,000 | 1,000 | 4.70% | 0.9868 | 92.65% | 98.63% | 86.50% | 92.17% | 0.387 / 0.941 s per s audio |

The built-in demo WAVs are synthetic and are not included in this table.

## Stack

- Vite, React, TypeScript
- FastAPI, ONNX Runtime, NumPy, SciPy, SoundFile
- ONNX Runtime Web for the published static app
- First-party FFT, YIN, WAV, and SHA-256 for secondary DSP and the forensic hash
