<p align="center">
  <img src="assets/logo.svg" alt="heed" width="72" height="72" />
</p>

<h1 align="center">heed</h1>

<p align="center">
  <strong>Local meeting transcription, speaker diarization, and AI notes for your Mac.</strong><br/>
  Live while you talk. A full, higher-accuracy pass when you stop. Your audio never leaves your machine.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-Apple_Silicon-111827?style=flat-square&logo=apple" alt="macOS on Apple Silicon" />
  <img src="https://img.shields.io/badge/Linux-experimental-F59E0B?style=flat-square&logo=linux&logoColor=white" alt="Linux: experimental" />
  <img src="https://img.shields.io/badge/100%25-local-10B981?style=flat-square" alt="100% local" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2563EB?style=flat-square" alt="MIT license" /></a>
</p>

<p align="center">
  <img src="assets/demo.gif" alt="heed demo: record a call, live transcript, speakers separated by voice, AI notes" width="100%" />
</p>

```bash
npx create-heed
```

> **Platform status, honestly:** heed is built and tested on **macOS with Apple Silicon** (M1 or newer, macOS 14+).
> **Linux is experimental**: the code path exists but lags the Mac engine and has known install gaps ([details](#platform-support)).
> **Windows is not supported.**

---

## Why heed

- **Nothing leaves your machine.** Speech recognition, diarization, and AI notes all run locally. No account, no API keys, no subscription, no upload.
- **Live and post-stop.** Text appears while you record. When you press stop, heed re-transcribes the whole recording with real timestamps for a clean final transcript.
- **Speakers by voice, not by login.** The final pass embeds each segment's voice and clusters by similarity, so it can tell people apart in any app, even when nobody is logged in.
- **Voice memory.** Rename a speaker once and heed recognizes that voice in later meetings. The voiceprints live in a local file on your disk.
- **Mic and system audio on separate channels.** Your voice and the call's audio are kept apart all the way through. That is how heed attributes your words to you and catches people talking over each other.
- **Fast on Apple Silicon.** Speech recognition (Parakeet TDT v3) and diarization run on the Apple Neural Engine through [FluidAudio](https://github.com/FluidInference/FluidAudio). On an M5 MacBook Air, heed's built-in benchmark measures about **139x real-time**: a 30 s clip is transcribed in about 0.2 s.
- **Works over any call.** Zoom, Meet, Teams, Discord, YouTube: if your Mac plays it, heed can capture it. Nobody else needs to install anything, and no bot joins your call.

---

## Install (macOS, Apple Silicon)

```bash
npx create-heed
```

The installer checks your machine first and installs only what's missing:

1. **Bun** (official installer), and **ffmpeg** and **Python 3.10–3.12** (through Homebrew if missing).
2. **The Neural Engine sidecar.** A small Swift binary (Parakeet + FluidAudio) built locally. This needs the Xcode Command Line Tools (`xcode-select --install`). Without them, heed falls back to MLX-Whisper on the GPU.
3. **System-audio permission.** macOS asks once for Screen Recording permission so heed can capture call audio through ScreenCaptureKit. If you say no, heed records your mic only.
4. **Ollama (optional).** It powers AI notes. heed recommends a model that fits your RAM; you choose which one.
5. **A self-test** (`doctor`) that transcribes and diarizes a sample to confirm everything works.

Then heed opens at `http://localhost:5170`, or as a floating always-on-top panel over your call.

```bash
npx create-heed update     # pull the latest, rebuild only what changed
npx create-heed doctor     # end-to-end health check
npx create-heed fallback   # install the MLX-Whisper engine if the sidecar can't build
```

<details>
<summary><strong>Manual install (from source)</strong></summary>

```bash
git clone https://github.com/hidech/heed.git
cd heed
bun install
bun run dev          # server + client + transcription service
# open http://localhost:5170
```

Requirements: Bun, Python 3.10–3.12 (in `.venv`), ffmpeg, and optionally Ollama.
On Apple Silicon, build the sidecar with `cd packages/transcription/native/heed-parakeet && swift build -c release`.

</details>

---

## Platform support

| | **macOS, Apple Silicon** | **Linux** | macOS, Intel | Windows |
|---|---|---|---|---|
| Status | **Supported, tested** | **Experimental** | Untested | Not supported |
| Speech recognition | Parakeet TDT v3 on the Neural Engine (MLX-Whisper fallback) | faster-whisper (NVIDIA CUDA, or CPU int8) | faster-whisper (CPU) | — |
| Live transcript | Streaming, updates under 1 s | 3 s chunks, every ~2 s | 3 s chunks | — |
| Live speaker labels | Yes | No (mic is "Me", call audio unlabeled until stop) | No | — |
| Post-stop diarization | FluidAudio + per-segment voice clustering, no token | pyannote 3.1 (gated model, see below) | pyannote 3.1 | — |
| Mic echo removal (no headphones) | Yes | No | No | — |
| Voice memory | Yes | Only if pyannote loads | Only if pyannote loads | — |
| System audio capture | ScreenCaptureKit (BlackHole fallback) | PipeWire / PulseAudio monitor | BlackHole | — |
| Meeting-app detector | No (uses `pactl`) | Yes | No | — |

**Linux, measured** (Ubuntu 26.04, 12-core CPU, 16 GB RAM, GTX 1650 4 GB on NVIDIA driver 620, December 2026). Test audio: a 30 s public-domain LibriVox clip, looped to 120 s. Same decode settings heed uses (beam 5).

| What | Result |
|---|---|
| Install (`npx create-heed`, with Python 3.12 and ffmpeg already present) | 31 min, 7.8 GB in `.venv` (includes the CUDA wheels) |
| Post-stop, 30 s mono recording | 2.0 s (`small` on the GPU) |
| Post-stop, 120 s stereo recording (mic + system) | 13.3 s |
| Live chunk, 3 s, through the server | 0.64 s |

**Whisper speed on that box.** Each cell: how many times faster than real time on the 120 s file · time to transcribe one 3 s live chunk (heed sends one every ~2 s, so live needs under 2 s).

| Model | CPU int8 | GTX 1650 `float16` | GTX 1650 `int8_float16` (what heed uses) | GPU memory, `int8_float16` |
|---|---|---|---|---|
| `base` | 17x · 0.64 s | 19x · 0.43 s | **44x · 0.22 s** | 0.3 GB |
| `small` | 5.5x · 1.86 s | 7x · 1.50 s | **18x · 0.53 s** | 0.5 GB |
| `medium` | 2.1x · 4.9 s | 2.6x · 4.3 s | **7x · 1.24 s** | 1.2 GB |
| `large-v3-turbo` | not measured | 3x · 6.5 s | **11x · 1.68 s** | 1.1 GB |

- All runs agree with the CPU transcript within about 3 % of words. The GPU does not trade accuracy for speed.
- GPU memory is the peak for the whole card, including the desktop (~50 MB). Every model fits in 4 GB.
- On GPUs without tensor cores heed uses `int8_float16`: GTX 16xx (measured on a 1650) and MX 4xx/5xx (same chip family, not measured). Other NVIDIA cards keep `float16`. Force one with `HEED_CUDA_COMPUTE_TYPE`.
- What heed picks on this box: `small` on the GPU for live and final. Before this change it ran `base` on the CPU at the same speed (post-stop 2.2 s and 14.2 s, live chunk 0.74 s). The start-up benchmark measures `small` at 15.0–15.1x, right at the 15x bar for live, so live can fall back to `base` on a busy machine.
- GPU memory while transcribing: 0.5 GB. With 1.5 GB held by another process to stand in for pyannote: 2.1 GB of 4 GB. Real pyannote is not tested yet (gated model).

**Experimental: Cohere Transcribe 2 Nano for the final pass (NVIDIA only, off by default).** Set `HEED_ENGINE=cohere-nano` and install `transformers>=5.27` in heed's venv by hand. Cohere then does the post-stop and file-upload transcript, and live stays on faster-whisper. If Cohere can't run (no CUDA, missing package, a language outside its 14, an error on a file), heed uses faster-whisper instead. Measured on the GTX 1650:

| Final model | WER, MLS Spanish test (120 clips, 20 speakers) | 120 s stereo post-stop | 30 min mono post-stop | Peak GPU memory (whole server) |
|---|---|---|---|---|
| faster-whisper `small` | 8.3 % | 13.5 s | 90 s | 0.7 GB |
| faster-whisper `large-v3` | 4.5 % | not measured | not measured | not measured |
| Cohere Transcribe 2 Nano | **3.4 %** | 12.5 s | 101 s | 3.1 GB |

- Cohere's word times land a median 40 ms from faster-whisper's on the 120 s clip (90th percentile 130 ms). That is good enough for speaker attribution, but diarization itself was not tested on this box (pyannote is gated).
- With `language: auto`, faster-whisper detects the language first. Spanish was detected on 118 of 120 clips, for a WER of 3.9 %.
- 3.1 GB leaves little room on a 4 GB card once pyannote is loaded too, and that case was not tested. On 4 GB, treat the flag as a trial.
- Long files are processed in 140 s windows (`HEED_COHERE_WINDOW_S`). Without them, a 30 min file ran out of memory on the 4 GB card.

**Not measured yet:** live capture from a real mic and call (no PulseAudio/PipeWire-Pulse on the test box), and diarization (needs the gated pyannote model and a Hugging Face token).

**Mac vs Linux, measured** (same 120 s and 3 s clips, December 2026). Mac: M5 MacBook Air, 16 GB, on battery with the lid closed and other apps open (low-power mode off, no thermal warning), so these may be a little low. Linux: the GTX 1650 box above.

| What | Mac M5 Air (Parakeet on the Neural Engine) | Linux GTX 1650 (`small`, `int8_float16`) |
|---|---|---|
| Whole-file transcription, 120 s | **147x** real time (0.8 s) | 18x (6.6 s) |
| Live updates | Streaming: 16 ms per 0.7 s update (95th percentile 28 ms) | One 3 s chunk every ~2 s: 0.64 s each |
| One 3 s chunk, one-shot | 0.05 s | 0.53 s |
| File upload, 30 s mono | 0.75 s | 2.0 s |
| File upload, 120 s stereo (mic + system) | 3.1 s | 13.3 s |
| Post-stop of a recording, 30 s mono (with diarization) | 0.8 s | not measured |
| Post-stop of a recording, 120 s stereo (diarization + echo removal) | 4.6 s | not measured (needs the gated pyannote model) |

Other engines on the same Mac (whole file · one 3 s chunk): MLX-Whisper `base` 112x · 0.08 s, `small` 48x · 0.17 s, `medium` 18x · 0.36 s, `large-v3` 4-bit 15x · 0.68 s; faster-whisper CPU `base` 22x · 0.38 s, `small` 8.4x · 1.18 s. MLX ignores beam size. Every engine's one-shot transcript, on both machines, agrees with the same reference within about 3 % of words. The test stereo file has the same audio on both channels, so it does not exercise a real mic + call mix.

One known accuracy gap on the Mac post-stop: Parakeet's timed pass (FluidAudio 0.15.3) can return nothing for the first 10–20 s of a file. In English this happened on 14 of 60 LibriVox clips from 12 readers, and on none of 21 Spanish clips. heed recovers the missing words from the one-shot pass (fully in 10 of the 14), but only in English. On the looped 120 s test clip it also drops about 10 words where the loop jumps back to the start; we have not seen that on unedited audio yet.

**Known Linux gaps** (help welcome):

- **The installer does not finish on a fresh Ubuntu 26.04.** heed needs Python 3.10–3.12 and Ubuntu 26.04 ships only 3.14. Install a 3.12 yourself first, for example with `uv python install 3.12`, then re-run. ffmpeg comes from `sudo apt install ffmpeg`.
- **Gated diarization model.** `pyannote/speaker-diarization-3.1` is gated on Hugging Face (accept its terms, download it once with your own token). Without it heed runs transcription-only: you get the full transcript after stop, without speaker labels.
- **Feature lag.** No live diarization, no echo removal, and no voice clustering in the final pass. These features use the Mac-only FluidAudio sidecar.

---

## How it works (Apple Silicon)

```
Your mic ──┐
           ├── ffmpeg ──► one stereo WAV   (L = you, R = the call)
System ────┘  (ScreenCaptureKit)
                     │
        ┌────────────┴─────────────┐
        │ LIVE, while you talk     │  Parakeet streaming ASR on the Neural Engine
        │ → text + speaker labels  │  + rolling-window diarization
        └────────────┬─────────────┘
                     │   you press stop
        ┌────────────┴─────────────┐
        │ POST-STOP, full pass     │  re-transcribe with per-token timestamps,
        │ → timestamps             │  embed every segment (WeSpeaker, 256-dim),
        │ → voice clustering       │  cluster by cosine similarity, strip mic echo,
        │ → known voices named     │  match against saved voiceprints
        └────────────┬─────────────┘
                     ▼
              Transcript + AI notes (Ollama, local)
```

ASR and diarization run as two resident processes, so the diarizer never blocks the transcriber.
On first run, heed benchmarks your hardware and picks models that fit it. A runtime governor steps down to a lighter model if live transcription falls behind.

---

## Features

- **Live + final transcript**, with real timestamps after stop.
- **Speaker diarization by voice**, plus **voice memory** across meetings. Merge two speakers in one click when the diarizer splits a voice.
- **AI notes with templates**: summary, 1-on-1, standup, interview, brainstorm, customer call, or your own. They run locally through Ollama.
- **Smart titles** generated from the transcript, in the language that was spoken.
- **Floating panel**: an always-on-top window (Chrome `--app`) to record without leaving your call.
- **Crash recovery**: audio is written to disk as you record, so you can recover it on next launch.
- **`#tags`** in session titles to organize by client, project, or topic.
- **English and Spanish UI**, detected from your system.
- **Offline** once installed.

---

## Project layout

```
packages/
├── client/         Vite + React 19 + TypeScript + Zustand
├── server/         Bun: HTTP, SSE, ffmpeg capture, Ollama proxy
├── transcription/  Python: engine router (Parakeet / MLX-Whisper / faster-whisper), diarization, voice memory
│   └── native/heed-parakeet/   Swift sidecar: Parakeet + FluidAudio (CoreML) + heed-syscap (ScreenCaptureKit)
├── shared/types/   types shared by client and server
├── desktop/        floating-panel launcher
└── cli/            npx create-heed
```

```bash
bun run dev       # start everything
bun run build     # build the client
bun run desktop   # open the floating panel
```

---

## Roadmap

- [ ] Linux: zero-token diarization (replace or mirror the gated pyannote model)
- [ ] Linux: per-segment voice clustering and live speaker labels, matching the Mac engine
- [ ] Installer: provision Python 3.12 automatically on distros that ship only 3.13+
- [ ] Meeting-app detector on macOS
- [ ] Export to Markdown, Obsidian, and Notion
- [ ] Search across all sessions
- [ ] Global record shortcut

---

## Community

- **[heed-macos](https://github.com/augustocbx/heed-macos)** by Augusto César Batista Xavier ([@augustocbx](https://github.com/augustocbx)): a macOS adaptation of heed with menu bar controls, automatic recording when a Slack call starts, audio playback synced to the transcript, and Brazilian Portuguese transcription.

Built something on top of heed? Open a PR to add it here.

---

## Contributing

Issues and PRs are welcome, especially from **Linux users**. The [known gaps](#platform-support) above are the best place to start.
Run `bun run dev`, then `npx create-heed doctor` to check your setup. When you [open an issue](https://github.com/hidech/heed/issues), please include the doctor output.

If heed is useful to you, **a star helps other people find it.**

## License

[MIT](LICENSE)

## Acknowledgments

Inspired by [trx](https://github.com/crafter-station/trx) by [CrafterStation](https://www.crafterstation.com/). Apple Silicon inference by [FluidAudio](https://github.com/FluidInference/FluidAudio). Speech models: NVIDIA Parakeet TDT v3, OpenAI Whisper (via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [MLX](https://github.com/ml-explore/mlx-examples)), and [pyannote](https://github.com/pyannote/pyannote-audio).
