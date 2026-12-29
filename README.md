# VoiceShield

VoiceShield is a voice-clone and impersonation shield for the Dubai Police DeepfakeX Challenge, Digital Identity Protection track. It scores Arabic and English call audio with a HuBERT anti-spoofing model, applies gates chosen on calibration data, and steps up to a phonetic liveness check before a transaction moves. The console shows the measured spoof probability, a SHA-256 forensic packet, and the held-out error, including the cases the model misses. Code is Apache-2.0. Model weights are not in this repository; `scripts/install_model.py` installs a verified local ONNX file. Demo-clip licences are in `public/samples/SOURCES.md`. The MMS-TTS English clips are CC BY-NC 4.0 and are for non-commercial use.

## Benchmarks

Held-out counts are bona fide / spoof. Original gates are 0.35 / 0.70. Adapted gates are 0.83 / 0.93. Accuracy, precision, recall, F1, and FPR are at the step-up threshold. Positive class is spoof. Raw scores are in `benchmarks/results/`.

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

The adapted model is shipped because its mean EER across these five conditions is lower. In-the-Wild EER rose from 0.047 to 0.068. English telephony EER rose from 0.048 to 0.052.

The Arabic rows above use Piper and MMS spoofs that also appear in training. Leave-one-generator-out retrains the head without one family, selects alpha on calibration clips that exclude that family, and keeps gates 0.83 and 0.93.

| Condition | Model | N | EER | AUC | Acc | Precision | Recall | F1 | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arabic LOGO, Piper held out, clean | LOGO head | 200/100 | 0.037500000000000006 | 0.9968 | 0.9633333333333334 | 0.9320388349514563 | 0.96 | 0.9458128078817734 | 0.035 |
| Arabic LOGO, Piper held out, telephony | LOGO head | 200/100 | 0.06 | 0.98515 | 0.9433333333333334 | 0.9191919191919192 | 0.91 | 0.9145728643216081 | 0.04 |
| Arabic LOGO, MMS held out, clean | LOGO head | 200/100 | 0.10250000000000001 | 0.95965 | 0.79 | 0.9302325581395349 | 0.4 | 0.5594405594405595 | 0.015 |
| Arabic LOGO, MMS held out, telephony | LOGO head | 200/100 | 0.2025 | 0.8928 | 0.7533333333333333 | 0.7708333333333334 | 0.37 | 0.5 | 0.055 |
| Arabic SpeechT5 unseen, clean | shipped adapted | 200/40 | 0.0 | 1.0 | 0.9833333333333333 | 0.9090909090909091 | 1.0 | 0.9523809523809523 | 0.02 |
| Arabic SpeechT5 unseen, telephony | shipped adapted | 200/40 | 0.0 | 1.0 | 0.9666666666666667 | 0.8333333333333334 | 1.0 | 0.9090909090909091 | 0.04 |

Holding out MMS is the weaker result: clean spoof recall at 0.83 is 0.4, and telephony spoof recall is 0.37. The shipped model caught all 40 SpeechT5 clips. SpeechT5 ClArTTS and the Piper ClArTTS voice share a recording domain.

## How to run

```bash
npm install
python3 -m pip install -r requirements.txt
python3 scripts/install_model.py
python3 -m pytest -q
npm run build
python3 -m uvicorn server.app:app --host 127.0.0.1 --port 8080
```

`scripts/install_model.py` copies a verified local `voiceshield-dubai.fp16.onnx`. The expected SHA-256 is `b12b5a94183158dbe4b96660b0912d46f8a18791965dbd63cfb37a7715b610b1`. The adapted weights are not hosted and are not in this repository. Rebuild them with the scripts in `benchmarks/MODEL_CARD.md`, or place a verified local copy where the install script looks.

## Limitations

- Arabic bona fide evaluation audio is read speech, not Gulf call-centre audio.
- Common Voice train speakers in the downloaded shards: 23. FLEURS publishes no speaker ids.
- Arabic spoofs are Piper and MMS-TTS, not commercial clone systems. MMS-TTS Arabic is CC BY-NC 4.0.
- The shipped Arabic EERs 0.005 clean and 0.025 telephony used those same generator families in training and test.
- Leave-one-generator-out is weaker, especially with MMS held out: clean EER 0.10250000000000001 and telephony EER 0.2025, with step-up spoof recall 0.4 and 0.37.
- The third Arabic source is 40 SpeechT5 ClArTTS clips. SpeechT5 and the Piper voice both use ClArTTS recordings.
- The English generated demo clip from Piper was missed and is kept as `deepfake-english.wav`.
- The generated challenge reply was also missed by the model. The clone simulation fails on latency.
- MMS-TTS English, used for the replacement demo clip and the clone reply, is CC BY-NC 4.0 and non-commercial.
- In-the-Wild and English telephony EER are worse than the original model.
- Scores are spoof probabilities, not courtroom likelihoods.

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

Built-in sample buttons show a verdict immediately from scores computed offline by the same shipped model, hash `b12b5a94…`. The page labels those verdicts as precomputed and offers a button to re-run the live model. Uploads and microphone clips still wait for the live model and show the download progress bar.

On this VM, one local API score of `genuine-arabic.wav` took 1.960581897998054 s wall time after the model was loaded. The earlier static browser path, which waited for the model before any verdict, reached a verdict in 16182 ms on a cold localhost load and 10099 ms on a cached reload. On the static host `http://127.0.0.1:8090`, three cold browser loads of the English deepfake button reached a precomputed verdict in 2394 ms, 1941 ms, and 2077 ms, while the model download was still in progress. Those localhost times are in `benchmarks/results/demo_first_verdict.json`. A published network download of the 189422508-byte model will still be slower than localhost when a live re-run, upload, or microphone clip is scored.

## Model

The shipped detector starts from `Tamarillo/voice-deepfake-guard-small-en` (Apache-2.0, HuBERT-base). This VM had no GPU, so the backbone stayed frozen. A light head was trained on cached layer means, then interpolated with the original head. Calibration selected interpolation weight 0.75.

- Shipped file: `voiceshield-dubai.fp16.onnx`
- SHA-256: `b12b5a94183158dbe4b96660b0912d46f8a18791965dbd63cfb37a7715b610b1`
- Full recipe, licences, and limitations: `benchmarks/MODEL_CARD.md`

Gates 0.83 and 0.93 were chosen on the calibration split only.

Shipped FP16 CPU latency on 30 Arabic held-out clips, 1 thread: p50 0.8118469285036554 s/clip, p95 2.149049301796549 s/clip. Leave-one-generator-out raw scores are in `benchmarks/results/logo_piper.json`, `logo_mms.json`, and `arabic_speecht5_unseen.json`.

## Demo clips

`public/samples/` holds licensed clips. Sources, licences, and measured verdicts are in `public/samples/SOURCES.md`.

The one-click English deepfake is `deepfake-english-mms.wav`. It was the first declared candidate in source order and sentence order with duration 3–8 s and spoof probability at least 0.93. Sixteen candidates were scored, and 16 reached the block gate. The selected clip scored 0.9995987877312589.

`deepfake-english.wav` scored 0.004319874854360359 and was allowed. That Piper miss stays in the repo and in the benchmark record.

The genuine challenge simulation uses LibriSpeech utterance `6930-75918-0007`, risk 0, latency 320 ms, and passes. The clone simulation uses a generated MMS reply that the model scored 0.32978734142458355, risk 33. That reply is a model miss. The simulation fails because 950 ms exceeds the 650 ms limit.

## Reproduce

Dataset build, head training, interpolation, and scoring:

```bash
python3 benchmarks/build_dubai_sets.py
python3 benchmarks/train_head.py
python3 benchmarks/select_interpolation.py
python3 benchmarks/export_adapted_onnx.py --head /tmp/voiceshield-models/dubai-head/interpolated_head.pt
python3 benchmarks/eval_dubai.py --model-name interpolated-alpha-0.75 --onnx /tmp/voiceshield-models/dubai-interp/voiceshield-dubai.onnx --workers 3 --out benchmarks/results/dubai_interpolated.json
python3 benchmarks/eval_logo.py --family piper --workers 3
python3 benchmarks/eval_logo.py --family mms --workers 3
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

## Challenge, forensics, language

A `STEP-UP CHALLENGE` opens a one-time English or Arabic phonetic prompt. A response passes only when the latency is within 650 ms and the reply's model risk is below 50. The genuine simulation plays a recorded LibriSpeech reply. The clone simulation plays a generated MMS-TTS reply.

Each analysis hashes the PCM with SHA-256 and stores the model id, spoof probability, window scores, and gate.

The header toggles English and Arabic, including RTL layout. The Model & Benchmarks tab shows the table above.
