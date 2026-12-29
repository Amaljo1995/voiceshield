# Demo sample sources

These clips are the built-in judge scenarios. Selection used a fixed rule, and the shipped model was scored afterwards. A miss is listed here.

| File | What it is | Source | Licence | Shipped-model score |
| --- | --- | --- | --- | --- |
| `genuine-english.wav` | Genuine English read speech, first LibriSpeech test-clean row in parquet order with duration 3–8 s, trimmed to at most 8 s, resampled to 16 kHz | LibriSpeech test-clean, utterance `6930-75918-0000`, speaker 6930, via `openslr/librispeech_asr` | CC BY 4.0 | spoof probability 4.668100757680506e-05, ALLOW |
| `genuine-arabic.wav` | Genuine Arabic read speech, first FLEURS `ar_eg` test row in file order with duration 3–8 s | Google FLEURS `ar_eg` test, file `18374334934488271994.wav` | CC BY 4.0 | spoof probability 0.09180509590354388, ALLOW |
| `deepfake-english.wav` | English speech generated for this demo. Not a recording of a person. | Piper `en_US-ljspeech-medium`, text: “Please confirm the transfer before I read the account number.” LJ Speech training data is public domain. | Generated clip; Piper voice trained on public-domain LJ Speech | spoof probability 0.004319874854360359, ALLOW. **Miss.** The model did not flag this generated clip. |
| `deepfake-arabic.wav` | Arabic speech generated for this demo. Not a recording of a person. | Piper `ar_JO-clartts-medium`, text: “من فضلك أكد التحويل قبل أن أقرأ رقم الحساب.” | CC BY 4.0 dataset licence stated on the Piper model card | spoof probability 0.9999947081193324, BLOCK |
| `genuine-arabic-telephony.wav` | The genuine Arabic clip after the fixed telephony channel: 8 kHz, 300–3400 Hz band-pass, G.711 mu-law, back to 16 kHz | Derived from `genuine-arabic.wav` | CC BY 4.0, same as the source clip | spoof probability 0.8836375863384681, STEP-UP at gates 0.83 / 0.93 |

Scores were measured by posting each WAV to the local ONNX Runtime CPU service. The console uploads the same WAV bytes, so the on-screen gate uses this score. The probabilities do not depend on the gate thresholds.

Common Voice Arabic was used for training and held-out evaluation. Those clips are not redistributed in this folder.
