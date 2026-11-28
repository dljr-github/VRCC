# Qwen3-ASR

`tools/bench_qwen3.py` measures Alibaba's Qwen3-ASR 0.6B and 1.7B
(Apache-2.0 as published by Alibaba, not re-checked here) against the STT
models VRCC already ships, on short clips, on the GPU. The harness (`tools/bench_qwen3.py` and its helpers) is on the
`stt-qwen3-asr-bench` branch and is not in this tree. Each model runs in its own process, so load
time and GPU memory are that model's alone.

```powershell
python tools/bench_qwen3.py --models qwen3-0.6b-gguf,qwen3-1.7b-gguf,sense-voice-small,large-v3-turbo,small `
    --device cuda --llama-server C:\path\to\llama-server.exe
python tools/bench_qwen3.py --models qwen3-0.6b-int8 --device cpu --utterances 30
python tools/bench_qwen3.py --report bench_results/qwen3 bench_results/qwen3_rep --models <ids>
```

Model ids are `qwen3-<0.6b|1.7b>-gguf` (llama-server), `qwen3-<size>-<fp32|int8>`
(onnxruntime, `tools/qwen3_engine.py`) or any VRCC registry id. `--arms`
reruns part of the measurement into an existing result file. `--report`
renders tables from result folders; given several folders it keeps, per timed
cell, the pass with the lowest median wait.

## Runtimes tried

| runtime | model files | result on the RTX 5090 |
|---|---|---|
| llama.cpp b12171 `llama-server`, CUDA | ggml-org `Qwen3-ASR-0.6B-GGUF` and `1.7B-GGUF`, Q8_0 with the Q8_0 mmproj | Works. The server needs no change; its `/completion` endpoint takes the audio as base64 WAV. This is the GPU path measured below. |
| onnxruntime-gpu 1.22.0, fp32 | ModelScope `zengshuishui/Qwen3-ASR-onnx` | Works on sm_120 with the CUDA execution provider. Slow, because the decoder's key/value cache goes through host memory on every step. Measured below, labelled as a wrapper limit. |
| onnxruntime, int8 | same repository, and sherpa-onnx's int8 package | Loads on CUDA but runs slower than on the CPU. Measured on the CPU only. |
| sherpa-onnx 2.0.1 CUDA wheel (`+cuda12.cudnn9`, cp312, Windows) | the int8 package and the fp32 files | Installs and runs on the 5090. fp32 loads its external data files fine. No faster than the onnxruntime wrapper, and it has no option to force the language, so it was used only as a cross-check on the wrapper's text. |
| `handy-computer/Qwen3-ASR-0.6B-gguf` | | Needs transcribe.cpp, not llama.cpp. Not used. |
| transformers on PyTorch | | Not tried: torch is not installed in the venv and the others worked. |

Spot checks on one 5.08 s Japanese clip from the sherpa package (read by
hand while choosing a runtime, not produced by the bench tool):

- sherpa int8 0.6B: 0.63 to 0.70 s on the CPU, 1.83 s on CUDA.
- onnxruntime wrapper, 1.7B int8: 1.07 to 1.19 s on the CPU, 2.7 to 3.4 s on CUDA.
- sherpa fp32 0.6B: 1.05 s on CUDA, 1.51 to 1.57 s on the CPU. The wrapper's fp32 on CUDA took 0.92 to 1.04 s.
- llama-server, 0.6B Q8_0: 0.08 s once warm (first request 0.57 s).
- The first CUDA call after install took 64 s in sherpa's runtime and 49 s in onnxruntime (kernel compilation, presumably for sm_120). Later processes started in seconds.
- The wrapper and sherpa produced the same fp32 text on the two clips compared, which checks the wrapper's mel features, prompt and decoding.

llama-server prints a warning that audio input is experimental in this build.

## What is measured

Clips: FLEURS test split (`--split test`), not the dev split earlier docs
used, so absolute numbers here do not line up with NEMOTRON.md; the baselines
were rerun on the same clips.

- Whole: 60 sentences per language, evenly spaced, one recording each (13.3 s
  average for ja, 13.1 s ko, 12.4 s zh). CER ignores punctuation, spaces and
  case (`bench_fleurs.normalize`).
- Shortest: the 30 shortest sentences per language (8.2 s ja, 6.6 s ko, 5.8 s
  zh on average). FLEURS has no clips near the 1 to 3 s the app's VAD hands
  over, so this is the closest set with a reference text.
- Cut: the same 60 whole clips, each cut to 1.8 s starting 0.1 s before the
  first speech (`tools/bench_clips.py`: first run of three 20 ms frames above
  three times the noise floor and 15% of the 95th percentile level). The cut
  is identical for every model. A cut has no matching reference, so there is
  no CER on it. It gives latency, RTF, empty output and language errors.
  Language errors are the engine's own report on auto, and a script check on
  forced (kana or Han for ja, hangul for ko, Han without kana for zh), so ja
  against zh confusion on Han-only text is under-counted.
- English: 100 LibriSpeech test-clean clips of 2.6 s or less (2.22 s average),
  Whisper-normalised WER.
- Non-speech: 30 clips each of digital silence, white noise at -50 dBFS and
  synthetic non-speech noise (hum, sweep, clicks, pink noise at -30 dBFS),
  1.8 s each. Reported as the fraction with any letters or digits in the
  output, after dropping Qwen3-ASR's `language None` header.
- Wait is the time from handing the audio to the engine to having the text
  (for llama-server this includes the local HTTP call and the WAV encoding).
  RTF is total wait over total audio. Quality gates are open for the VRCC
  models, as in bench_fleurs, and no VAD sits in front, so the non-speech
  numbers are the raw models, not the app.
- Forced means the language was set (Qwen3-ASR: `language <Name><asr_text>`
  appended to the prompt). Auto means it was left to the model.
- Qwen3-ASR decodes greedily with a cap of 20 tokens per second of audio plus
  32.

Machine: AMD Ryzen 9 9950X3D, 62 GB RAM, RTX 5090 32 GB, driver 621.14, CUDA
toolkit 12.8, Windows 11. Run on 2026-11-08 (llama.cpp b12171, onnxruntime-gpu
1.22.0, faster-whisper 1.2.1, tokenizers 0.23.1, sherpa-onnx 2.0.1). The GPU was shared: a game process held 2.8 GB when checked, and whole-GPU
used memory read 5.0 to 8.9 GB before and during the session, so timings
drift.
Whole, cut and English were each run twice and the tables keep the lower
median per cell (the first fp32 pass for the 1.7B model put its ja cut at
1.267 s and the second at 0.274 s). CER and WER come from the first pass. The
tables below are the llama.cpp rows for Qwen3-ASR plus the VRCC baselines; the
onnxruntime rows are in their own tables further down.

## GPU, Qwen3-ASR through llama.cpp against the VRCC models

Load and GPU memory (process peak from the Windows GPU Process Memory counter,
which for the llama.cpp rows is the llama-server process; the CUDA context is
inside every figure):

| model | runtime | load | process GPU memory peak |
|---|---|---|---|
| sense-voice-small | VRCC engine | 2.3 s | 724 MiB |
| large-v3-turbo | VRCC engine | 3.5 s | 1564 MiB |
| small | VRCC engine | 1.7 s | 860 MiB |
| qwen3-0.6b Q8_0 | llama.cpp b12171 | 1.2 s | 2476 MiB |
| qwen3-1.7b Q8_0 | llama.cpp b12171 | 1.8 s | 3774 MiB |

Whole clips, language forced. Each cell is CER, then the median and p90 wait:

| model | ja | ko | zh |
|---|---|---|---|
| sense-voice-small | 6.3%, 0.19 / 0.24 s | 8.0%, 0.20 / 0.24 s | 8.0%, 0.18 / 0.25 s |
| large-v3-turbo | 6.6%, 0.13 / 0.18 s | 4.7%, 0.12 / 0.15 s | 9.0%, 0.12 / 0.18 s |
| small | 14.4%, 0.24 / 0.40 s | 8.1%, 0.21 / 0.29 s | 14.1%, 0.20 / 0.37 s |
| qwen3-0.6b Q8_0 | 7.6%, 0.14 / 0.20 s | 4.5%, 0.15 / 0.20 s | 7.5%, 0.12 / 0.16 s |
| qwen3-1.7b Q8_0 | 5.3%, 0.17 / 0.25 s | 3.3%, 0.19 / 0.25 s | 6.3%, 0.13 / 0.20 s |

Shortest 30 clips, CER with the language forced / on auto:

| model | ja | ko | zh |
|---|---|---|---|
| sense-voice-small | 7.1% / 7.3% | 12.4% / 12.3% | 10.0% / 10.6% |
| large-v3-turbo | 4.0% / 4.0% | 10.1% / 10.1% | 13.3% / 13.2% |
| small | 13.3% / 13.3% | 12.1% / 12.1% | 18.7% / 33.6% |
| qwen3-0.6b Q8_0 | 10.0% / 9.5% | 9.7% / 9.7% | 8.4% / 8.4% |
| qwen3-1.7b Q8_0 | 5.9% / 6.0% | 7.4% / 7.4% | 6.7% / 6.7% |

1.8 s cuts, language forced, median / p90 wait, then RTF, then the share of
outputs in the wrong language on auto and the share empty on auto:

| model | ja wait | ko wait | zh wait | RTF ja/ko/zh | wrong language, auto ja/ko/zh | empty, auto ja/ko/zh |
|---|---|---|---|---|---|---|
| sense-voice-small | 0.080 / 0.099 s | 0.081 / 0.098 s | 0.081 / 0.097 s | 0.05/0.05/0.05 | 6.7/0.0/0.0% | 0.0/0.0/0.0% |
| large-v3-turbo | 0.066 / 0.084 s | 0.062 / 0.070 s | 0.065 / 0.082 s | 0.04/0.03/0.04 | 6.7/0.0/0.0% | 0.0/0.0/0.0% |
| small | 0.074 / 0.107 s | 0.066 / 0.084 s | 0.072 / 0.089 s | 0.04/0.04/0.04 | 6.8/1.7/0.0% | 1.7/0.0/0.0% |
| qwen3-0.6b Q8_0 | 0.058 / 0.073 s | 0.055 / 0.070 s | 0.048 / 0.066 s | 0.03/0.03/0.03 | 0.0/0.0/0.0% | 6.7/0.0/0.0% |
| qwen3-1.7b Q8_0 | 0.064 / 0.085 s | 0.071 / 0.085 s | 0.056 / 0.077 s | 0.04/0.04/0.03 | 3.4/0.0/0.0% | 3.3/0.0/0.0% |

English, 100 short LibriSpeech clips:

| model | WER forced | WER auto | wait median / p90 | RTF |
|---|---|---|---|---|
| sense-voice-small | 5.2% | 5.2% | 0.099 / 0.115 s | 0.045 |
| large-v3-turbo | 3.5% | 3.5% | 0.057 / 0.062 s | 0.025 |
| small | 3.5% | 3.5% | 0.059 / 0.075 s | 0.027 |
| qwen3-0.6b Q8_0 | 2.1% | 2.1% | 0.053 / 0.073 s | 0.026 |
| qwen3-1.7b Q8_0 | 1.9% | 1.9% | 0.062 / 0.081 s | 0.029 |

Non-speech input, 30 clips per kind, share with text in the output as
silence / white noise / non-speech noise:

| model | language forced to en | forced to ja | auto |
|---|---|---|---|
| sense-voice-small | 100/100/100% | 100/100/90% | 100/100/77% |
| large-v3-turbo | 100/100/100% | 100/100/100% | 100/100/100% |
| small | 100/100/80% | 0/0/0% | 100/100/80% |
| qwen3-0.6b Q8_0 | 100/100/100% | 100/100/13% | 0/0/0% |
| qwen3-1.7b Q8_0 | 100/100/100% | 100/100/100% | 0/0/0% |

What came out (first three clips of each kind):

- sense-voice-small: "I." on silence and white noise, "Yeah." on the non-speech noise (en); "こ。" (ja); "그." on auto.
- large-v3-turbo: "Thank you." (en), "ご視聴ありがとうございました" (ja), "Thank you." and "Obrigado." on auto.
- small: "you" (en); on auto, Georgian-looking letter runs on silence and white noise.
- qwen3-0.6b Q8_0: "The.", "I'm.", "Oh." (en); "はい。", "ええ。", "うん。" (ja).
- qwen3-1.7b Q8_0: "The first was the first.", "Okay.", "Woo.", "Fire alarm.", "Hey Google." (en); "このように。", "はい。" (ja).
- Both Qwen3-ASR sizes on auto: `language None` and nothing else, on all 90 clips.

## GPU, Qwen3-ASR through onnxruntime fp32

Same clips and settings, through the wrapper in `tools/qwen3_engine.py`. The
text is close to the llama.cpp rows (see below). The waits are slow for a GPU: on the 5.08 s clip, 0.6B
fp32 took 48 ms for the prefill and 41 ms per generated token over 20 decoder
calls (a hand-run timing, not from the bench tool). When building the 1.7B
int8 sessions on CUDA, onnxruntime warned of 342 and 480 inserted Memcpy nodes
in two of them. The likely cause is the wrapper: the decoder takes its
key/value cache as input and returns the new entries, so the cache goes
through host memory on every token. That was not isolated.

| model | load | process GPU memory peak | ja / ko / zh whole wait median | 1.8 s cut wait median, ja / ko / zh | English wait median |
|---|---|---|---|---|---|
| qwen3-0.6b fp32 | 3.6 s | 5384 MiB | 1.17 / 1.39 / 0.71 s | 0.247 / 0.301 / 0.220 s | 0.245 s |
| qwen3-1.7b fp32 | 4.9 s | 10644 MiB | 1.17 / 1.35 / 0.71 s | 0.274 / 0.327 / 0.220 s | 0.251 s |

Whole-clip CER for ja / ko / zh is 7.6 / 4.4 / 6.4% (0.6B) and 5.3 / 3.2 /
5.8% (1.7B), against 7.6 / 4.5 / 7.5% and 5.3 / 3.3 / 6.3% for Q8_0. English
WER is 2.1% and 1.9% for both. On the shortest clips, language forced, fp32
gives 8.1 / 9.7 / 8.1% (0.6B) and 6.0 / 7.8 / 6.7% (1.7B), against 10.0 / 9.7
/ 8.4% and 5.9 / 7.4 / 6.7% for Q8_0. The gaps run both ways and reach 1.9
points once (0.6B ja, shortest), so Q8_0 shows no consistent loss on these
sets. With the language left on auto, the 1.7B fp32 model's zh went to 12.4%
on the shortest clips with 3.3% of outputs in the wrong language.

## CPU, onnxruntime int8

int8 is not a GPU option (see the runtimes table). These are the CPU numbers
for the same packages, 4 threads, with 30 whole clips per language and 50
English clips, so they are a smaller sample than the GPU tables. Single pass.

| model | ja / ko / zh whole CER | whole wait median, ja / ko / zh | cut wait median, ja / ko / zh | English WER forced / auto, wait |
|---|---|---|---|---|
| qwen3-0.6b int8 | 9.8 / 4.5 / 6.5% | 1.08 / 1.30 / 0.78 s | 0.255 / 0.270 / 0.210 s | 2.5% / 8.6%, 0.239 s |
| qwen3-1.7b int8 | 6.8 / 6.3 / 7.5% | 2.13 / 2.47 / 1.48 s | 0.514 / 0.550 / 0.436 s | 4.0% / 4.0%, 0.487 s |

On auto the 0.6B int8 model returned empty or marker-only output on silence,
and text on 10% of the white-noise clips (a bare "None", a bare marker, one
English phrase). The 1.7B int8 model produced text on 6.7% of them. Forced, both
hallucinated on silence like the fp32 models, and in Japanese the 0.6B int8
model looped ("このシステムは、" repeated until the token cap).

## Reading the numbers

Against sense-voice-small and large-v3-turbo, through llama.cpp on the GPU:

- Qwen3-ASR 1.7B beats both on whole-clip CER in all three languages (ja 5.3%
  against 6.3% and 6.6%, ko 3.3% against 8.0% and 4.7%, zh 6.3% against 8.0%
  and 9.0%) and on English (1.9% against 5.2% and 3.5%), at a wait that sits in
  the same 0.05 to 0.25 s band. It costs more memory: 3.8 GB against 0.7 and
  1.6 GB.
- Qwen3-ASR 0.6B beats SenseVoice in ko and zh and loses in ja (7.6% against
  6.3%); against turbo it wins zh, ties ko (4.5% against 4.7%) and loses ja
  (7.6% against 6.6%). It wins English (2.1%). Memory is 2.5 GB.
- No confidence intervals were computed, so gaps of about a point between
  neighbouring cells should not be read as a ranking. The 1.7B lead over
  turbo on whole clips is 1.3 points in ja, 1.4 in ko and 2.7 in zh, and 1.6
  points in English, so only zh stands well clear of that doubt. On the
  shortest clips turbo is ahead in ja (4.0% against 5.9%) and the 1.7B lead
  elsewhere is 2.7 points in ko and 6.6 in zh.
- On 1.8 s cuts the Qwen3-ASR waits (0.048 to 0.071 s) are level with
  sense-voice-small (0.080 s) and turbo (0.066 s). Language errors on auto are
  not worse than the baselines'. Auto mode returned nothing for 3 to 7% of
  the Japanese cuts, which is a miss on real speech.
- Forcing the language makes Qwen3-ASR hallucinate on silence as readily as
  the others do (100% with the gates open). Left on auto it answered
  `language None` for all 90 silence and noise clips of each size. That is the
  one place it is clearly better than the baselines, and it argues for running
  auto and treating `language None` as no speech, with the cost above.
- The onnxruntime fp32 wrapper takes 4 to 8 times the wait for about the same
  text and uses 2 to 3 times the memory. It is not a deployment path.

Verdict, for the cases measured. Qwen3-ASR 1.7B Q8_0 on llama.cpp is ahead of
sense-voice-small and large-v3-turbo on whole-clip Japanese, Korean, Chinese
and English at similar latency, with the one exception of Japanese on the
shortest clips, where turbo wins. It is a candidate for a higher-accuracy GPU
tier that can spare about 4 GB. This needs a
build with the Qwen3-ASR audio path (b12171 has it). The 0.6B model is
inconclusive against turbo and SenseVoice for CJK, and ahead on English. int8 on the CPU
is too slow for the 1.7B model and not better than SenseVoice for the 0.6B.
The CPU-only tier is not served.

## Limits

- Read speech from FLEURS and LibriSpeech, not casual speech, not VRChat's
  microphone noise, not overlapping voices. The recording session that
  unblocks those measurements has not happened.
- One CER pass; timings are the better of two passes on a GPU shared with a
  running game. The int8 CPU rows are a single pass with 30 and 50 clips.
- The shortest FLEURS clips are 5 to 8 s; the 1.8 s cuts have no reference, so
  accuracy on app-sized segments is not measured, only waits and language
  errors.
- Non-speech clips are synthetic and the models ran without the app's VAD and
  gates. The app's gates were not applied to Qwen3-ASR and would need their own
  signal.
- llama.cpp's audio path is marked experimental in this build.
- GPU memory is the process peak while running these clips; a longer clip or
  a second request slot could raise it. Only one request ran at a time.
- Streaming, long-form audio, context prompts and other languages were not
  tried.
