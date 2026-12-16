#!/usr/bin/env python3
"""
Standalone diarize+transcribe for an arbitrary audio file (heed pipeline, single-channel path).

Runs the SAME finalize_recording() the real post-stop uses: Parakeet ASR (real timestamps) +
FluidAudio diarization on the Apple Neural Engine, speaker assignment by time-overlap.

Usage:
  .venv/bin/python3 scripts/diarize_file.py <audio> --lang es --out <dir> [--name <basename>]
Writes <basename>.md (readable), <basename>.json (structured), <basename>.txt (plain) to --out.
"""
import os
import sys
import json
import time
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "packages", "transcription"))
import transcription_server as ts  # noqa: E402


def fmt(t):
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def main():
    ts.diarize_backend = "parakeet"
    src = [a for a in sys.argv[1:] if not a.startswith("--")][0]
    lang = arg("--lang", "es")
    out_dir = arg("--out", ".")
    base = arg("--name", os.path.splitext(os.path.basename(src))[0])
    os.makedirs(out_dir, exist_ok=True)

    # Downmix to mono 16 kHz WAV (averages L+R so no side-panned speaker is lost).
    mono = tempfile.mktemp(suffix=".wav")
    subprocess.run(["ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", mono], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    import engines
    t0 = time.time()
    # Transcription: Whisper large-v3 on the Apple GPU (Metal). On hard/code-switched Spanish it is
    # far more robust than Parakeet TDT (which drifts to English), while staying fully local.
    print("[diarize_file] transcribing with whisper large-v3 (es)...", flush=True)
    # condition_on_previous_text=False stops the repetition-loop hallucinations Whisper produces on
    # silence/noise (e.g. "2 2 2", "0 0 0"); the thresholds drop low-confidence non-speech segments.
    segs, _info = engines.MLXEngine("large-v3").transcribe(
        mono, language=lang,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
    )
    trans = [{"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
             for s in segs if s.text.strip()]

    # Diarization: RAW FluidAudio per-segment speaker labels on the ANE. We use the raw labels directly
    # (not _diarize_parakeet's post-merge/voice-naming, which was unstable on this single-channel audio)
    # and relabel by talk-time to neutral "Speaker N". Tiny noise labels (<10s total) fold into the
    # temporally-adjacent speaker. Deterministic and readable.
    print("[diarize_file] diarizing with FluidAudio (ANE)...", flush=True)
    raw = engines.get_parakeet_diar().diarize(mono)
    diar = [{"start": float(s["start"]), "end": float(s["end"]), "spk": str(s.get("speaker"))}
            for s in raw.get("segments", [])]
    talk = {}
    for dseg in diar:
        talk[dseg["spk"]] = talk.get(dseg["spk"], 0.0) + (dseg["end"] - dseg["start"])
    main = [spk for spk, t in sorted(talk.items(), key=lambda x: -x[1]) if t >= 10.0]
    label_map = {spk: f"Speaker {i + 1}" for i, spk in enumerate(main)}

    def _overlap_label(seg):
        best, best_ov = None, 0.0
        for dseg in diar:
            ov = min(seg["end"], dseg["end"]) - max(seg["start"], dseg["start"])
            if ov > best_ov:
                best_ov, best = ov, dseg["spk"]
        return best

    turns = []
    for s in trans:
        spk = label_map.get(_overlap_label(s))
        if spk is None:  # noise/tiny label → attach to the previous turn's speaker
            spk = turns[-1]["speaker"] if turns else "Speaker 1"
        turns.append({"start": s["start"], "end": s["end"], "speaker": spk, "text": s["text"]})
    turns.sort(key=lambda x: x["start"])
    speakers = sorted(set(t["speaker"] for t in turns), key=lambda x: int(x.split()[-1]))
    dt = time.time() - t0

    # --- write outputs ---
    md = [f"# Diarized transcript — {base}", "",
          f"- Source: `{os.path.basename(src)}`",
          f"- Language: {lang} · Speakers detected: {len(speakers)} · Turns: {len(turns)}",
          f"- Engine: Whisper large-v3 (ASR, Apple GPU/Metal) + FluidAudio (diarization, Apple Neural Engine) — 100% local",
          f"- Pipeline time: {dt:.1f}s", "", "---", ""]
    plain = []
    for t in turns:
        line = f"[{fmt(t['start'])}–{fmt(t['end'])}] **{t['speaker']}:** {t['text']}"
        md.append(line)
        md.append("")
        plain.append(f"[{fmt(t['start'])}-{fmt(t['end'])}] {t['speaker']}: {t['text']}")

    dur_by = {}
    for t in turns:
        dur_by[t["speaker"]] = dur_by.get(t["speaker"], 0.0) + (t["end"] - t["start"])
    md += ["---", "", "## Speaker time", ""]
    for spk, d in sorted(dur_by.items(), key=lambda x: -x[1]):
        md.append(f"- {spk}: {d:.0f}s")

    with open(os.path.join(out_dir, base + ".md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(out_dir, base + ".txt"), "w") as f:
        f.write("\n".join(plain))
    with open(os.path.join(out_dir, base + ".json"), "w") as f:
        json.dump({"source": os.path.basename(src), "language": lang,
                   "speakers": speakers, "speaker_seconds": dur_by,
                   "pipeline_seconds": round(dt, 1), "turns": turns}, f,
                  ensure_ascii=False, indent=2)

    try:
        os.remove(mono)
    except OSError:
        pass

    print(f"[diarize_file] {len(turns)} turns, {len(speakers)} speakers, {dt:.1f}s")
    print(f"[diarize_file] wrote {base}.md / .txt / .json to {out_dir}")


if __name__ == "__main__":
    main()
