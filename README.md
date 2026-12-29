# VoiceShield

Real-time voice-clone and impersonation shield for the **Dubai Police DeepfakeX Challenge**  
Track: **Digital Identity Protection — Real-Time Voice-Clone & Impersonation Shield**

VoiceShield scores a call with a neural anti-spoofing model. The gate is the model's spoof probability. Spectral, pitch, silence, and coherence traces stay on screen only as secondary explainability.

## The problem

UAE emergency lines, government service desks, and bank contact centres receive Arabic and English calls, often over a phone codec. A useful defense has to score the audio that arrived, show the measured error, and step up to a liveness check before a transaction moves.

## Architecture

```
microphone / upload / scenario WAV
        |
        v
 resample to 16 kHz mono
        |
        v
 4.0 s windows, 2.0 s hop
        |
        v
 HuBERT anti-spoofing model
 spoof probability per window
        |
        v
 max window probability -> risk 0-100
        |
   +----+------------------+
   v    v                  v
 ALLOW  STEP-UP         BLOCK & ESCALATE
 <0.83  0.83-0.93       >=0.93
        |
        v
 phonetic challenge + latency timer
        |
        v
 SHA-256 forensic packet (PCM discarded)
```

Local runs use `POST /api/v1/analyze`. The published Grok Build host serves the Vite build and does not run this Python process, so the same ONNX file runs in the browser with ONNX Runtime Web. The page caches the model and shows download progress.

On this VM, one local API score of `genuine-arabic.wav` took 1.960581897998054 s wall time after the model was loaded. On the static browser path, a cold localhost load of the same clip reached a verdict in 16182 ms, including the 189422508-byte model download. A cached reload reached a verdict in 10099 ms. A published network download will be slower than this localhost measurement.

## Model

The shipped detector starts from `Tamarillo/voice-deepfake-guard-small-en` (Apache-2.0, HuBERT-base). This VM had no GPU, so the backbone stayed frozen. A light head was trained on cached layer means, then interpolated with the original head. Calibration selected interpolation weight 0.75.

- Shipped file: `voiceshield-dubai.fp16.onnx`
- SHA-256: `b12b5a94183158dbe4b96660b0912d46f8a18791965dbd63cfb37a7715b610b1`
- Full recipe, licences, and limitations: `benchmarks/MODEL_CARD.md`

Gates 0.83 and 0.93 were chosen on the calibration split only.

## Benchmarks

Held-out counts are bona fide / spoof. Original gates are 0.35 / 0.70. Adapted gates are 0.83 / 0.93. Raw scores are in `benchmarks/results/`.

Accuracy, precision, recall, F1, and FPR are at the step-up threshold. Positive class is spoof.

| Condition | Model | N | EER | AUC | Acc | Precision | Recall | F1 | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| In-the-Wild | original | 1000/1000 | 0.047 | 0.986799 | 0.9265 | 0.9863169897377423 | 0.865 | 0.9216835375599362 | 0.012 |
| In-the-Wild | adapted | 1000/1000 | 0.068 | 0.977313 | 0.941 | 0.9721627408993576 | 0.908 | 0.9389865563598758 | 0.026 |
| ASVspoof 2019 LA | original | 1000/1000 | 0.18 | 0.885518 | 0.828 | 0.9685714285714285 | 0.678 | 0.7976470588235295 | 0.022 |
| ASVspoof 2019 LA | adapted | 1000/1000 | 0.043 | 0.992568 | 0.9215 | 0.9929824561403509 | 0.849 | 0.9153638814016172 | 0.006 |
| Arabic clean | original | 200/200 | 0.19 | 0.91045 | 0.78 | 0.8181818181818182 | 0.72 | 0.7659574468085107 | 0.16 |
| Arabic clean | adapted | 200/200 | 0.005 | 0.999625 | 0.9875 | 0.9802955665024631 | 0.995 | 0.9875930521091811 | 0.02 |
| Arabic telephony | original | 200/200 | 0.245 | 0.86575 | 0.725 | 0.6785714285714286 | 0.855 | 0.7566371681415929 | 0.405 |
| Arabic telephony | adapted | 200/200 | 0.025 | 0.9974 | 0.9725 | 0.9609756097560975 | 0.985 | 0.9728395061728395 | 0.04 |
| English telephony | original | 1000/1000 | 0.048 | 0.989991 | 0.951 | 0.9546370967741935 | 0.947 | 0.9508032128514056 | 0.045 |
| English telephony | adapted | 1000/1000 | 0.052 | 0.982994 | 0.949 | 0.9498997995991983 | 0.948 | 0.948948948948949 | 0.05 |

The adapted model is shipped because its mean EER across these five conditions is lower. Two regressions remain: In-the-Wild EER 0.047 to 0.068, and English telephony EER 0.048 to 0.052.

Shipped FP16 CPU latency on 30 Arabic held-out clips, 1 thread: p50 0.8118469285036554 s/clip, p95 2.149049301796549 s/clip.

## Demo clips

`public/samples/` holds licensed clips. Sources, licences, and measured verdicts are in `public/samples/SOURCES.md`.

The generated English clip `deepfake-english.wav` scored 0.004319874854360359 and was allowed. That miss is part of the demo record.

## Reproduce

```bash
npm install
python3 -m pip install -r requirements.txt
# Rebuild or copy the adapted weights, then:
python3 scripts/install_model.py
python3 -m pytest -q
npm run build
python3 -m uvicorn server.app:app --host 127.0.0.1 --port 8080
```

Dataset build, head training, interpolation, and scoring:

```bash
python3 benchmarks/build_dubai_sets.py
python3 benchmarks/train_head.py
python3 benchmarks/select_interpolation.py
python3 benchmarks/export_adapted_onnx.py --head /tmp/voiceshield-models/dubai-head/interpolated_head.pt
python3 benchmarks/eval_dubai.py --model-name interpolated-alpha-0.75 --onnx /tmp/voiceshield-models/dubai-interp/voiceshield-dubai.onnx --workers 3 --out benchmarks/results/dubai_interpolated.json
```

The build script expects the downloaded corpora under `/tmp/voiceshield-adapt`. AMR-NB encoding needs `gcc` and `libopencore-amrnb-dev`:

```bash
gcc -O2 -o benchmarks/native/amrnb_roundtrip benchmarks/native/amrnb_roundtrip.c -lopencore-amrnb
```

## Deployment

Local and on-prem:

```bash
npm run build
python3 scripts/install_model.py
docker build -t voiceshield .
docker run --rm -p 8080:8080 voiceshield
```

The image expects `dist/` and `models/voiceshield-dubai.fp16.onnx` to exist before the build. Audio is scored in memory. The forensic packet stores a SHA-256 of the PCM, not the recording. The weights are gitignored, so they must be installed before `docker build`.

The published demo host is static. Judges using that host score audio in the browser after the model download. An on-prem install should use the FastAPI service so the first verdict does not wait on a browser model download.

Sovereign note: keep the ONNX file, the FastAPI service, and the forensic log inside the operator's network. The model does not call an external scoring API.

## Limitations

- Arabic bona fide evaluation audio is read speech, not Gulf call-centre audio.
- Common Voice train speakers in the downloaded shards: 23. FLEURS publishes no speaker ids.
- Arabic spoofs are Piper and MMS-TTS, not commercial clone systems. MMS-TTS Arabic is CC BY-NC 4.0.
- The English generated demo clip was missed.
- In-the-Wild and English telephony EER are worse than the original model.
- The built-in challenge reply is synthetic audio. On the local console, the fast simulated reply after the Arabic telephony step-up scored impersonation risk 88 and the liveness check failed.
- Scores are spoof probabilities, not courtroom likelihoods.

## Challenge, forensics, language

A `STEP-UP CHALLENGE` opens a one-time English or Arabic phonetic prompt. A response passes only when the latency is within 650 ms and the reply's model risk is below 50. Simulated replies are synthetic audio.

Each analysis hashes the PCM with SHA-256 and stores the model id, spoof probability, window scores, and gate.

The header toggles English and Arabic, including RTL layout. The Model & Benchmarks tab shows the table above.
