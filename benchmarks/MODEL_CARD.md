# VoiceShield Dubai model card

## Model

- Shipped id: `voiceshield-dubai-interp-a0.75`
- File: `voiceshield-dubai.fp16.onnx`
- SHA-256: `b12b5a94183158dbe4b96660b0912d46f8a18791965dbd63cfb37a7715b610b1`
- Size: 189,422,508 bytes
- Backbone: `Tamarillo/voice-deepfake-guard-small-en`, HuBERT-base, Apache-2.0, revision `97caf940337b93f81dbcbf7370cc14b7c6141593`
- What changed: the weighted layer sum, projector, and classifier. The HuBERT backbone stayed frozen.
- Interpolation: `0.75 * adapted_head + 0.25 * original_head`. Alpha 0.75 had the lowest mean calibration EER among 0.00, 0.25, 0.50, 0.75, and 1.00.
- Runtime input: 16 kHz mono, zero-mean unit-variance windows of 4.0 s, hop 2.0 s, clip score = maximum window spoof probability.
- Gates, chosen on the calibration split only: ALLOW below 0.83, STEP-UP from 0.83 to 0.93, BLOCK at or above 0.93.

## Hardware

This VM had no GPU. `nvidia-smi` was absent and `torch.cuda.is_available()` was false. Training and evaluation ran on CPU.

## Training recipe

1. Freeze HuBERT and cache the time-mean of each of the 13 hidden layers.
2. Train the layer-sum weights, projector, and classifier for 40 epochs, AdamW, learning rate 0.001, batch 64, class-balanced cross entropy.
3. Each training clip was used twice: clean, and after a random telephony augmentation.
4. Calibration clips were not used for gradient updates.
5. The fully adapted head improved Arabic and ASVspoof and regressed In-the-Wild. Interpolation weight was then chosen on calibration data only.

Telephony augmentation randomly applied G.711 mu-law, G.711 A-law, or AMR-NB at 12.2 kbit/s, optional noise between 18 and 32 dB SNR, and optional short synthetic reverb. The fixed test channel is 8 kHz, 300-3400 Hz, G.711 mu-law, then back to 16 kHz. ffmpeg in this environment decodes AMR-NB and has no AMR encoder, so AMR-NB encoding used the system OpenCORE library via `benchmarks/native/amrnb_roundtrip.c`.

## Data and licences

| Source | Role | Licence / note |
| --- | --- | --- |
| Common Voice Arabic, Hugging Face mirror `MohamedRashad/common-voice-18-arabic` | Arabic bona fide train, calibration, test | Dataset licence listed as CC0. Official train, validation, and test `client_id` sets did not overlap. The downloaded train split contained 23 speakers. |
| Google FLEURS `ar_eg` | Extra Arabic bona fide; one demo clip | CC BY 4.0. FLEURS does not publish speaker ids, so speaker disjointness cannot be checked. |
| Piper `ar_JO-clartts-medium` | Arabic spoofs, not voice clones | Model card states the ClArTTS dataset licence is CC BY 4.0. |
| `facebook/mms-tts-ara` | Additional Arabic spoofs | CC BY-NC 4.0. Used for training and held-out spoof evaluation. Not placed in the public demo folder. |
| ASVspoof 2019 LA train, mirror `Bisher/ASVspoof_2019_LA` | English train and calibration | Official LA train speakers are disjoint from the eval speakers used in the held-out test. The mirror card does not declare a licence. |
| ASVspoof 2019 LA eval and In-the-Wild | Held-out English tests, same 1,000+1,000 clips as the previous benchmark | Not used for training. Not redistributed in the demo. |
| LibriSpeech test-clean | English demo clip and genuine challenge reply | CC BY 4.0 |
| Piper `en_US-ljspeech-medium` | Known-miss English demo clip, kept in the repo | LJ Speech is public domain |
| `facebook/mms-tts-eng` | One-click English demo clip and generated challenge reply | CC BY-NC 4.0, non-commercial |
| `microsoft/speecht5_tts` | English demo candidates, scored and not selected | MIT. Speaker vector from `Matthijs/cmu-arctic-xvectors`, index 7306, MIT. |
| `MBZUAI/speecht5_tts_clartts_ar` | Third Arabic spoof source, unseen in training | CC BY-NC 4.0. Speaker vector from `herwoww/arabic_xvector_embeddings`, index 105, MIT. |

Mozilla Common Voice was not used as a voice-clone reference. Spoofs were generated from text.

## Held-out results

Positive class is spoof. Original rows use gates 0.35 / 0.70. Adapted rows use gates 0.83 / 0.93. Counts are bona fide / spoof.

| Condition | Model | N | EER | AUC | Acc @ step-up | Precision | Recall | F1 | FPR |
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

Regressions that remain after shipping the interpolated model:

- In-the-Wild EER rose from 0.047 to 0.068.
- English telephony EER rose from 0.048 to 0.052.
- The fully adapted head, before interpolation, had In-the-Wild EER 0.134 and English telephony EER 0.143. Those scores are in `benchmarks/results/dubai_after.json`.

Leave-one-generator-out uses the same 200 Arabic bona fide test clips. The held-out head is not the shipped file. Alpha was reselected on calibration clips that exclude the held-out family. Gates stayed 0.83 and 0.93.

| Condition | Model | N | EER | AUC | Acc @ step-up | Precision | Recall | F1 | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arabic LOGO, Piper held out, clean | LOGO head, alpha 0.75 | 200/100 | 0.037500000000000006 | 0.9968 | 0.9633333333333334 | 0.9320388349514563 | 0.96 | 0.9458128078817734 | 0.035 |
| Arabic LOGO, Piper held out, telephony | LOGO head, alpha 0.75 | 200/100 | 0.06 | 0.98515 | 0.9433333333333334 | 0.9191919191919192 | 0.91 | 0.9145728643216081 | 0.04 |
| Arabic LOGO, MMS held out, clean | LOGO head, alpha 0.75 | 200/100 | 0.10250000000000001 | 0.95965 | 0.79 | 0.9302325581395349 | 0.4 | 0.5594405594405595 | 0.015 |
| Arabic LOGO, MMS held out, telephony | LOGO head, alpha 0.75 | 200/100 | 0.2025 | 0.8928 | 0.7533333333333333 | 0.7708333333333334 | 0.37 | 0.5 | 0.055 |
| Arabic SpeechT5 unseen, clean | shipped adapted | 200/40 | 0.0 | 1.0 | 0.9833333333333333 | 0.9090909090909091 | 1.0 | 0.9523809523809523 | 0.02 |
| Arabic SpeechT5 unseen, telephony | shipped adapted | 200/40 | 0.0 | 1.0 | 0.9666666666666667 | 0.8333333333333334 | 1.0 | 0.9090909090909091 | 0.04 |

FLEURS `ar_eg` test bona fide, n=80, is not an EER set. Original mean spoof probability 0.04015950880366524, allow rate at 0.35 = 0.9875. Adapted mean spoof probability 0.0193144848392103, allow rate at 0.83 = 1.0.

## Latency

Shipped FP16 model, ONNX Runtime CPU, 1 thread, first 30 Arabic held-out clips, one warmup discarded:

- seconds per clip p50 0.8118469285036554, p95 2.149049301796549
- seconds per audio second p50 0.20829877078061163, p95 0.34497057929992103

## Quantization check

Benchmarks above were scored with the FP32 export. FP16 differed by at most 0.00007526062427931114 on 20 Arabic bona fide clips and 0.0006213526328017749 on 15 In-the-Wild clips. INT8 dynamic quantization was rejected after one Arabic bona fide clip moved from 0.0069 to 0.5084.

## Limitations

- No Gulf conversational telephone corpus was available under a licence that allowed this download. Arabic bona fide audio is read speech.
- Common Voice train speakers in the downloaded shards: 23.
- FLEURS speaker ids are unpublished.
- Arabic spoofs used in training are two TTS systems, not a bank of commercial voice clones.
- The shipped Arabic EERs 0.005 and 0.025 used Piper and MMS in both training and test.
- Leave-one-generator-out, gates not retuned: Piper held out, clean EER 0.037500000000000006 and telephony EER 0.06. MMS held out, clean EER 0.10250000000000001 and telephony EER 0.2025. MMS held-out step-up recall is 0.4 clean and 0.37 telephony.
- SpeechT5 ClArTTS, 40 clips, shipped model: clean EER 0.0 and telephony EER 0.0. SpeechT5 and the Piper voice both use ClArTTS recordings.
- The Piper English demo clip was missed and remains in the repo.
- The generated challenge reply scored 0.32978734142458355 and was allowed. The clone simulation fails because 950 ms exceeds 650 ms.
- MMS-TTS English is CC BY-NC 4.0 and non-commercial. The redistributed demo clips `deepfake-english-mms.wav` and `challenge-clone.wav` inherit that restriction.
- ASVspoof mirror licence is undeclared.
- MMS-TTS Arabic is non-commercial.
- The published Grok Build host serves the static app. Browser inference downloads the FP16 model. Local Docker/on-prem can run the FastAPI service.
