# Demo sample sources

These clips are the built-in judge scenarios and the challenge simulations. Selection used a rule declared before scoring, in `benchmarks/demo_candidate_protocol.json`. Every candidate score is in `benchmarks/results/demo_candidates.json`.

| File | What it is | Source | Licence | Shipped-model score |
| --- | --- | --- | --- | --- |
| `genuine-english.wav` | Genuine English read speech, first LibriSpeech test-clean row in parquet order with duration 3–8 s, trimmed to at most 8 s, resampled to 16 kHz | LibriSpeech test-clean, utterance `6930-75918-0000`, speaker 6930, via `openslr/librispeech_asr` | CC BY 4.0. Attribution: LibriSpeech, https://www.openslr.org/12 | spoof probability 4.668100757680506e-05, ALLOW |
| `genuine-arabic.wav` | Genuine Arabic read speech, first FLEURS `ar_eg` test row in file order with duration 3–8 s | Google FLEURS `ar_eg` test, file `18374334934488271994.wav` | CC BY 4.0. Attribution: Google FLEURS `ar_eg` | spoof probability 0.09180509590354388, ALLOW |
| `deepfake-english-mms.wav` | English speech generated for the one-click demo. Not a recording of a person. Selected as the first declared candidate, in source order then sentence order, with duration 3–8 s and spoof probability at least 0.93. | `facebook/mms-tts-eng`, seed 20261229, text: “Please confirm the transfer before I read the account number.” | CC BY-NC 4.0, non-commercial. Attribution: facebook/mms-tts-eng. | spoof probability 0.9995987877312589, BLOCK |
| `deepfake-english.wav` | Known miss, kept for the benchmark record. Not the one-click demo clip. | Piper `en_US-ljspeech-medium`, text: “Please confirm the transfer before I read the account number.” LJ Speech training data is public domain. | Generated clip; Piper voice trained on public-domain LJ Speech | spoof probability 0.004319874854360359, ALLOW. **Miss.** |
| `deepfake-arabic.wav` | Arabic speech generated for this demo. Not a recording of a person. | Piper `ar_JO-clartts-medium`, text: “من فضلك أكد التحويل قبل أن أقرأ رقم الحساب.” | CC BY 4.0 dataset licence stated on the Piper model card. Attribution: ClArTTS via Piper `ar_JO-clartts-medium` | spoof probability 0.9999947081193324, BLOCK |
| `genuine-arabic-telephony.wav` | The genuine Arabic clip after the fixed telephony channel: 8 kHz, 300–3400 Hz band-pass, G.711 mu-law, back to 16 kHz | Derived from `genuine-arabic.wav` | CC BY 4.0, same as the source clip. Attribution: Google FLEURS `ar_eg` | spoof probability 0.8836375863384681, STEP-UP at gates 0.83 / 0.93 |
| `challenge-human.wav` | Genuine challenge reply. First LibriSpeech test-clean row in parquet order with duration 2–4 s, excluding `6930-75918-0000`. | LibriSpeech test-clean, utterance `6930-75918-0007`, speaker 6930 | CC BY 4.0. Attribution: LibriSpeech, https://www.openslr.org/12 | spoof probability 0.0003106965459306638, risk 0, ALLOW. The genuine simulation uses 320 ms and passes. |
| `challenge-clone.wav` | Generated challenge reply. Same MMS English source and seed as the selected demo clip. | `facebook/mms-tts-eng`, text: “Repeat amber falcon seven two, pause, then nine one.” | CC BY-NC 4.0, non-commercial. Attribution: facebook/mms-tts-eng. | spoof probability 0.32978734142458355, risk 33, ALLOW. **Model miss.** The clone simulation still fails because the simulated latency is 950 ms, above the 650 ms limit. |

English demo candidates scored: 16. Caught at the block gate 0.93: 16. Caught at the step-up gate 0.83: 16. The eight MMS clips and the eight SpeechT5 clips were all scored. Five of those clips fell inside the 3–8 s window. The selection rule picked `mms_eng_00.wav`, now `deepfake-english-mms.wav`.

Challenge human candidates scored: 1. The first clip in parquet order that met the duration rule scored risk 0, so later extracted rows were not scored.

Scores were measured with the shipped FP16 ONNX file and the sliding-window protocol. The console shows those scores immediately as precomputed verdicts, labelled with model hash `b12b5a94`, and can re-run the live model.

Attribution for the redistributed recordings: LibriSpeech, CC BY 4.0, https://www.openslr.org/12; Google FLEURS `ar_eg`, CC BY 4.0. The Arabic generated demo clip follows the CC BY 4.0 ClArTTS licence stated on the Piper `ar_JO-clartts-medium` model card. The Piper LJSpeech clip is generated from a voice trained on public-domain LJ Speech.

CC BY-NC 4.0 clips in this folder: `deepfake-english-mms.wav` and `challenge-clone.wav`. Those two files are non-commercial.

Common Voice Arabic was used for training and held-out evaluation. Those clips are not redistributed in this folder. Model weights and bulk corpora are not in this repository.
