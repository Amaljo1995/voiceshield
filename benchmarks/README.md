# VoiceShield benchmarks

The current shipped-model comparison is in `benchmarks/MODEL_CARD.md` and `benchmarks/results/dubai_before.json`, `dubai_after.json`, and `dubai_interpolated.json`. Leave-one-generator-out Arabic results are in `benchmarks/results/logo_piper.json` and `benchmarks/results/logo_mms.json`. The unseen SpeechT5 Arabic set is in `benchmarks/results/arabic_speecht5_unseen.json`. Demo candidate scores are in `benchmarks/results/demo_candidates.json`. Adapted gate metrics in the model card are recomputed from those raw scores at 0.83 and 0.93. The older English-only tables below remain the previous official run of the unadapted checkpoint, including its 0.35 / 0.70 gates. The built-in demo clips are now the licensed files listed in `public/samples/SOURCES.md`.

AMR-NB encoding for training augmentation needs the local encoder:

```bash
gcc -O2 -o benchmarks/native/amrnb_roundtrip benchmarks/native/amrnb_roundtrip.c -lopencore-amrnb
```

These numbers were measured on this machine with the same sliding-window pipeline the app serves. They are not copied from a model card.

## Model

- Id: `Tamarillo/voice-deepfake-guard-small-en`
- Revision: `97caf940337b93f81dbcbf7370cc14b7c6141593`
- File: `onnx/model_fp16.onnx`
- SHA-256: `c8639f5d54f49a32676626fe99de10867740457ccf409457e5e355e644e03b62`
- Licence: Apache-2.0
- Source: https://huggingface.co/Tamarillo/voice-deepfake-guard-small-en

## Protocol

- Decode to mono float32 and score at 16 kHz. Both public sets used here are already 16 kHz.
- Window 64,000 samples (4.0 s), hop 32,000 samples (2.0 s). Clips shorter than 1.0 s are zero-padded to 1.0 s. Clips of 4.0 s or less are one window.
- Each window is zero-mean / unit-variance normalized, matching the checkpoint preprocessor.
- Spoof probability is softmax class 0. The clip score is the **maximum** window probability.
- Label 0 is bonafide. Label 1 is spoof.
- Positive class for precision, recall, and F1 is spoof.
- EER is the point where the bonafide false-accept rate and the spoof miss rate are closest, sweeping the measured scores.
- Latency is end-to-end `analyze_pcm` wall time divided by clip duration, in CPU seconds per second of audio. The first clip is a warmup and is not included. The machine was otherwise idle: 4 CPU cores, ONNX Runtime CPU, FP16 graph.

## Splits

Calibration and test clips are disjoint. Calibration seed is 11. Test seed is 20261229. Each split is balanced.

| Split | Dataset | Bonafide | Spoof | Pool |
| --- | --- | ---: | ---: | ---: |
| Calibration | ASVspoof 2019 LA eval | 250 | 250 | 71,237 |
| Calibration | In-the-Wild | 250 | 250 | 31,779 |
| Test | ASVspoof 2019 LA eval | 1,000 | 1,000 | 71,237 |
| Test | In-the-Wild | 1,000 | 1,000 | 31,779 |

Sources:

- ASVspoof 2019 LA eval: https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA (ODC-By packaging of the LA eval partition)
- In-the-Wild: https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild (Apache-2.0 packaging)

The full eval partitions were downloaded. The reported test sets are balanced subsets of those partitions, not the full imbalanced trials. ASVspoof 2019 LA eval has 7,355 bonafide and 63,882 spoof clips. In-the-Wild has 19,963 bonafide and 11,816 spoof clips.

## Gate

The served gate is:

| Spoof probability | Risk | Gate |
| --- | ---: | --- |
| `< 0.35` | 0–34 | ALLOW |
| `0.35–0.70` | 35–69 | STEP-UP CHALLENGE |
| `≥ 0.70` | 70–100 | BLOCK & ESCALATE |

Risk is `round(spoof_probability * 100)`.

On the pooled calibration split (500 bonafide, 500 spoof), max-window scoring at 0.35 had false-positive rate 0.014 and recall 0.770. At 0.70 it had false-positive rate 0.012 and precision 0.9837. An automatic 5% FPR cut landed at 0.0747, and a 95% precision cut landed at 0.0993. Those two cuts are too close to form a step-up band, so they were not adopted. The test split was not used to choose the gate.

## Test results

### ASVspoof 2019 LA eval, balanced subset

| Metric | Value |
| --- | ---: |
| Trials | 2,000 (1,000 bonafide / 1,000 spoof) |
| EER | 0.1800 |
| EER threshold | 0.04698537451353232 |
| AUC | 0.885518 |
| Accuracy at 0.35 | 0.828 |
| Precision at 0.35 | 0.9685714285714285 |
| Recall at 0.35 | 0.678 |
| F1 at 0.35 | 0.7976470588235295 |
| False-positive rate at 0.35 | 0.022 |
| Accuracy at 0.70 | 0.811 |
| Precision at 0.70 | 0.987460815047022 |
| Recall at 0.70 | 0.630 |
| F1 at 0.70 | 0.7692307692307693 |
| Latency p50 (s CPU / s audio) | 0.38565327361058865 |
| Latency p95 (s CPU / s audio) | 0.925070884029726 |

Confusion counts at 0.35: TP 678, FP 22, TN 978, FN 322.  
Confusion counts at 0.70: TP 630, FP 8, TN 992, FN 370.

### In-the-Wild, balanced subset

| Metric | Value |
| --- | ---: |
| Trials | 2,000 (1,000 bonafide / 1,000 spoof) |
| EER | 0.0470 |
| EER threshold | 0.03769263757007264 |
| AUC | 0.986799 |
| Accuracy at 0.35 | 0.9265 |
| Precision at 0.35 | 0.9863169897377423 |
| Recall at 0.35 | 0.865 |
| F1 at 0.35 | 0.9216835375599362 |
| False-positive rate at 0.35 | 0.012 |
| Accuracy at 0.70 | 0.9205 |
| Precision at 0.70 | 0.9952885747938751 |
| Recall at 0.70 | 0.845 |
| F1 at 0.70 | 0.9140075716603568 |
| Latency p50 (s CPU / s audio) | 0.3867529815540328 |
| Latency p95 (s CPU / s audio) | 0.9414133412048056 |

Confusion counts at 0.35: TP 865, FP 12, TN 988, FN 135.  
Confusion counts at 0.70: TP 845, FP 4, TN 996, FN 155.

## Model selection measurements

Before the official sliding-window run, three checkpoints were scored on one shared balanced sample: seed 20261229, 800 bonafide and 800 spoof per dataset. That selection protocol used a single window: AASIST-L's first 64,600 samples, and the Tamarillo models' first 4.0 s. Raw selection output is `results/model_selection.json`.

| Model | ASVspoof 2019 LA EER | ASVspoof AUC | In-the-Wild EER | In-the-Wild AUC |
| --- | ---: | ---: | ---: | ---: |
| AASIST-L | 0.0075 | 0.999565625 | 0.45375 | 0.5777765625 |
| voice-deepfake-guard-tiny-en | 0.2400 | 0.8212359375 | 0.2025 | 0.864525 |
| voice-deepfake-guard-small-en FP16 | 0.17625 | 0.8861375 | 0.0725 | 0.980403125 |

AASIST-L is the strongest in-domain ASVspoof 2019 LA model and the weakest In-the-Wild model. The small HuBERT checkpoint was selected for the deployed shield because In-the-Wild is the closer generalization check, its licence allows this prototype, and CPU inference finished.

## What these numbers do not cover

- The four built-in VoiceShield WAVs are synthetic. They are not part of either table.
- Neither public set is Arabic, Gulf-accented, or recorded on a UAE 999/901 trunk.
- The published browser runtime uses the same ONNX file, but the latency table above is the Python ONNX Runtime CPU path.

## Reproduce

```bash
python3 -m pip install -r requirements.txt
python3 scripts/fetch_model.py
python3 benchmarks/eval.py --download --out benchmarks/results
```

`--download` fetches the parquet shards into `/tmp/voiceshield-data/`. Pass `--asv-dir` and `--itw-dir` if the shards are already elsewhere. Raw per-clip scores are in `results/benchmark_results.json`.
