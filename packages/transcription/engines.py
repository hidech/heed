"""Transcription engine abstraction — pick the FASTEST backend per hardware/OS.

  Apple Silicon  → Parakeet TDT v3    (FluidAudio, Apple Neural Engine — the fastest, the default)
                   MLX-Whisper is only a FALLBACK when the Parakeet sidecar isn't built.
  NVIDIA (CUDA)  → faster-whisper      (CTranslate2 on CUDA: float16, or int8_float16 on GPUs
                                        without tensor cores — see cuda_compute_type)
  CPU-only       → faster-whisper      (CTranslate2 on CPU, int8)

Every adapter exposes the SAME interface as faster-whisper:
    transcribe(wav_path, language=None, **opts) -> (segments_iterable, info)
where each segment has .start/.end/.text and info has .language. This keeps the
rest of heed (live + final + dual-channel) unchanged — pure low-coupling swap.

Linux/Windows note: mlx is only importable on Apple Silicon, so the MLX path is
never selected elsewhere — the CUDA/CPU path (current behavior) is untouched.
"""
import re
import sys
import platform
import os
import json
import wave
import subprocess
import threading


class _Seg:
    """Lightweight stand-in for faster-whisper's Segment (only fields heed uses)."""
    __slots__ = ("start", "end", "text")

    def __init__(self, start, end, text):
        self.start = start
        self.end = end
        self.text = text


class _Info:
    __slots__ = ("language",)

    def __init__(self, language):
        self.language = language


# Parakeet TDT v3 (FluidAudio) transcribes these 28 European languages and NO others —
# anything else silently falls back to English, so the UI must only offer these on Apple
# Silicon. Mirrors FluidAudio's `enum Language` (Shared/TokenLanguageFilter.swift).
# Parakeet has NO language auto-detection: without an explicit language it assumes English.
PARAKEET_LANGUAGES = [
    "en", "es", "fr", "de", "it", "pt", "ro", "nl", "da", "sv", "fi", "hu", "et", "lv",
    "lt", "mt", "pl", "cs", "sk", "sl", "hr", "bs", "ru", "uk", "be", "bg", "sr", "el",
]


def supported_languages(engine_kind):
    """Return (codes, supports_auto) for the active engine.
    Parakeet → its 28 langs, no auto-detect. Whisper (mlx/ctranslate2) → None (all) + auto."""
    if engine_kind == "parakeet":
        return PARAKEET_LANGUAGES, False
    return None, True  # None = the full Whisper list the client already has


def is_apple_silicon():
    return sys.platform == "darwin" and platform.machine() == "arm64"


def mlx_available():
    """True only on Apple Silicon WITH mlx-whisper installed."""
    if not is_apple_silicon():
        return False
    try:
        import mlx_whisper  # noqa: F401
        return True
    except Exception:
        return False


# Logical model name -> mlx-community HF repo (public, no token).
_MLX_REPOS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    # 4-bit large-v3: measured same accuracy as fp16 but ~1.5x faster and ~1/3 the memory
    # on Apple Silicon — lets more machines afford the most accurate tier.
    "large-v3": "mlx-community/whisper-large-v3-mlx-4bit",
}

# faster-whisper-specific kwargs that mlx_whisper.transcribe does not accept.
_MLX_DROP = {"vad_filter", "vad_parameters", "beam_size", "best_of", "compute_type", "device"}


class CTranslate2Engine:
    """faster-whisper (CTranslate2): excellent on CPU and NVIDIA/CUDA."""

    kind = "ctranslate2"

    def __init__(self, model_name, device="cpu", compute_type="int8"):
        if device == "cuda":
            # CTranslate2 finds cuBLAS/cuDNN only if something loaded them first; the pip CUDA
            # wheels are loaded by importing torch. Without this, CUDA needs LD_LIBRARY_PATH.
            try:
                import torch  # noqa: F401
            except Exception:
                pass
        from faster_whisper import WhisperModel
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.model = WhisperModel(model_name, device=device, compute_type=compute_type)

    def transcribe(self, wav_path, language=None, **opts):
        # Already returns (generator, info) with .start/.end/.text and info.language.
        return self.model.transcribe(wav_path, language=language, **opts)


class MLXEngine:
    """mlx-whisper: runs Whisper on the Apple GPU (Metal) using unified memory."""

    kind = "mlx"

    def __init__(self, model_name):
        import mlx_whisper
        self._mlx = mlx_whisper
        self.model_name = model_name
        self.repo = _MLX_REPOS.get(model_name, _MLX_REPOS["small"])

    def transcribe(self, wav_path, language=None, **opts):
        kwargs = {k: v for k, v in opts.items() if k not in _MLX_DROP}
        r = self._mlx.transcribe(wav_path, path_or_hf_repo=self.repo, language=language, **kwargs)
        segs = [
            _Seg(s.get("start", 0.0), s.get("end", 0.0), s.get("text", ""))
            for s in r.get("segments", [])
        ]
        return iter(segs), _Info(r.get("language", language))


# --- Parakeet / FluidAudio sidecar (Apple Silicon only) ---------------------------------
# A resident Swift process (packages/transcription/native/heed-parakeet) runs Parakeet ASR on
# the Apple Neural Engine — far faster than Whisper. heed talks to it over newline-delimited
# JSON on stdin/stdout. Only used when its binary has been built (Apple Silicon).
_SIDECAR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "heed-parakeet")
_SIDECAR_BIN = os.path.join(_SIDECAR_DIR, ".build", "release", "heed-parakeet")
_parakeet_singleton = None
_parakeet_diar_singleton = None
_parakeet_lock = threading.Lock()


def parakeet_available():
    """True on Apple Silicon when the sidecar binary has been built."""
    return is_apple_silicon() and os.path.exists(_SIDECAR_BIN)


def _wav_duration(path):
    try:
        with wave.open(path) as w:
            return w.getnframes() / float(w.getframerate() or 16000)
    except Exception:
        return 0.0


class ParakeetEngine:
    """Talks to the resident Swift sidecar. One model for all languages/tiers, so `model_name`
    is ignored. Same interface as the Whisper engines: transcribe() -> (segments_iter, info)."""

    kind = "parakeet"

    def __init__(self, role="all", diar_cu=None):
        # role: "asr" (transcription, ANE) | "diar" (diarization, GPU) | "all" (both, single process).
        # Splitting ASR and diarization into two processes on different compute units lets them run
        # TRULY in parallel — the diarizer never blocks the transcriber (measured: +2ms contention).
        env = dict(os.environ, HEED_ROLE=role)
        if diar_cu:
            env["HEED_DIAR_CU"] = diar_cu
        self.role = role
        self.proc = subprocess.Popen(
            [_SIDECAR_BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env,
        )
        self.lock = threading.Lock()
        self.proc.stdout.readline()  # consume the {"ready":...} line

    def _request(self, obj, timeout_lines=200):
        with self.lock:
            self.proc.stdin.write(json.dumps(obj) + "\n")
            self.proc.stdin.flush()
            # CoreML/ANE can print noisy "E5RT ..." lines to STDOUT during model load/inference,
            # polluting the JSON protocol. Be robust: skip non-JSON lines and parse from the first
            # "{" on a line (the E5RT text has no brace and gets prepended to the response line).
            for _ in range(timeout_lines):
                line = self.proc.stdout.readline()
                if not line:
                    return {"ok": False, "error": "sidecar closed"}
                i = line.find("{")
                if i < 0:
                    continue
                try:
                    return json.loads(line[i:])
                except Exception:
                    continue
            return {"ok": False, "error": "bad sidecar response"}

    def transcribe(self, wav_path, language=None, **opts):
        lang = language if language else "auto"
        r = self._request({"cmd": "transcribe", "wav": wav_path, "language": lang})
        text = (r.get("text", "") if r.get("ok") else "").strip()
        segs = [_Seg(0.0, _wav_duration(wav_path), text)] if text else []
        return iter(segs), _Info(language or "auto")

    def transcribe_ts(self, wav_path, language=None):
        """Full transcription WITH per-token timestamps (for post-stop re-transcription). Returns
        {"text": str, "tokens": [{"t","s","e"}, ...]}. Uses the multilingual manager in the sidecar,
        which — unlike the fast English one-shot — exposes Parakeet TDT tokenTimings."""
        lang = language if language else "auto"
        # A long file can emit noisy E5RT lines before the (single) JSON response; give it headroom.
        r = self._request({"cmd": "transcribe-ts", "wav": wav_path, "language": lang}, timeout_lines=2000)
        if not r.get("ok"):
            return {"text": "", "tokens": []}
        return {"text": r.get("text", ""), "tokens": r.get("tokens", [])}

    def diarize(self, wav_path):
        """Speaker segments + per-speaker 256-dim voice embeddings via FluidAudio CoreML
        (no gated token). Apple Silicon only. Returns {"segments": [...], "embeddings": {sid: [...]}}."""
        r = self._request({"cmd": "diarize", "wav": wav_path})
        if not r.get("ok"):
            return {"segments": [], "embeddings": {}}
        return {"segments": r.get("segments", []), "embeddings": r.get("embeddings", {})}

    # --- Live streaming (Nemotron multilingual): real-time commit/partial, per channel ---
    def stream_start(self, language=None, channel="mic"):
        """Open/reset a streaming session for a channel ("mic" | "sys")."""
        return self._request({"cmd": "stream-start", "language": language or "en", "channel": channel}).get("ok", False)

    def stream_feed(self, wav_path, channel="mic"):
        """Append the NEW audio segment; returns the growing partial transcript (stable prefix)."""
        r = self._request({"cmd": "stream-feed", "wav": wav_path, "channel": channel})
        return r.get("partial", "") if r.get("ok") else ""

    def stream_finish(self, channel="mic"):
        """End the stream → final text (== what was on screen)."""
        r = self._request({"cmd": "stream-finish", "channel": channel})
        return r.get("text", "") if r.get("ok") else ""

    # --- Live streaming diarization (Sortformer): speakers in real time ---
    def diar_start(self):
        return self._request({"cmd": "diar-start"}).get("ok", False)

    def diar_feed(self, wav_path):
        """Append NEW audio → current finalized speaker timeline [{speaker,start,end}, ...]."""
        r = self._request({"cmd": "diar-feed", "wav": wav_path})
        return r.get("segments", []) if r.get("ok") else []

    def diar_finish(self):
        r = self._request({"cmd": "diar-finish"})
        return r.get("segments", []) if r.get("ok") else []


def tokens_to_segments(tokens, max_gap=0.7, max_dur=12.0):
    """Merge Parakeet subword tokens into sentence-ish segments with real timestamps.

    Parakeet TDT emits SentencePiece tokens where a LEADING SPACE marks a word start (e.g. " dé",
    "j", "ame" -> "déjame"). We first stitch tokens into words, then group words into segments,
    breaking on sentence-final punctuation, a pause longer than max_gap, or max_dur seconds.
    Returns [{"start": float, "end": float, "text": str}].
    """
    # 1) tokens -> words
    words = []
    for tk in tokens:
        t = tk.get("t", "")
        s = float(tk.get("s", 0.0))
        e = float(tk.get("e", 0.0))
        if t.startswith(" ") or not words:
            words.append({"start": s, "end": e, "text": t.strip()})
        else:
            words[-1]["text"] += t
            words[-1]["end"] = e
    words = [w for w in words if w["text"]]
    return words_to_segments(words, max_gap=max_gap, max_dur=max_dur)


def words_to_segments(words, max_gap=0.7, max_dur=12.0):
    """Group timed words [{"start","end","text"}] into sentence-ish segments, breaking on
    sentence-final punctuation, a pause longer than max_gap, or max_dur seconds."""
    segs = []
    cur = None
    for i, w in enumerate(words):
        if cur is None:
            cur = {"start": w["start"], "end": w["end"], "text": w["text"]}
        else:
            cur["text"] += " " + w["text"]
            cur["end"] = w["end"]
        ends_sentence = cur["text"][-1:] in ".?!…"
        too_long = (cur["end"] - cur["start"]) > max_dur
        next_gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 1e9
        if ends_sentence or too_long or next_gap > max_gap:
            segs.append(cur)
            cur = None
    if cur:
        segs.append(cur)
    return segs


def _norm_words(text):
    """[(original_word, normalized)] for words with at least one letter/digit."""
    import re as _re
    out = []
    for w in (text or "").split():
        n = _re.sub(r"[^\w']", "", w.lower()).strip("'")
        if n:
            out.append((w, n))
    return out


def parakeet_timed_segments(asr, wav_path, language=None):
    """Post-stop segments with real timestamps from Parakeet, guarding a lost opening.

    Measured on FluidAudio 0.15.3 (v3 multilingual AsrManager, used for token timings): on some
    files the first ~10-20 s come back EMPTY (a 30 s LibriVox clip lost its first 38 of 102 words;
    a 14 s cut of it returned nothing), while the English one-shot model reads them fine. The same
    words decode fine later in a file, so it is a start-of-file decoder issue, not the audio.
    Guard, triggered by the local symptom (first timed word starts late): run the fast one-shot
    transcribe (~0.8 s per 120 s on an M5); if the timed pass's first words appear further into the
    one-shot text, prepend the words before them as one segment that ends where the timed tokens
    begin. The recovered span is capped by what can be spoken in that gap, so a mismatch never
    pulls in text from later in the file. Non-English one-shot uses the same multilingual manager,
    so this only recovers English. Returns [{"start","end","text"}].
    """
    tok = asr.transcribe_ts(wav_path, language)
    segs = tokens_to_segments(tok.get("tokens", []))
    first_start = segs[0]["start"] if segs else None
    if segs and first_start < LATE_START_S:
        return segs  # opening is there: nothing to guard
    dur = _wav_duration(wav_path)
    if not segs and dur > SHORT_FILE_S:
        return segs  # a long file with no words is silence (e.g. an echo-cleaned mic), not a lost opening
    # One-shot only the opening (up to a few seconds past the first timed word): cheap on long files.
    head_s = dur if not segs else min(dur, first_start + 4.0)
    head_path = _wav_head(wav_path, head_s) if 0 < head_s < dur else wav_path
    try:
        one = list(asr.transcribe(head_path, language=language)[0])
        full_text = one[0].text if one else ""
    except Exception:
        return segs
    finally:
        if head_path != wav_path:
            try:
                os.remove(head_path)
            except OSError:
                pass
    full = _norm_words(full_text)
    if not full:
        return segs
    if not segs:
        return [{"start": 0.0, "end": round(dur, 2), "text": full_text.strip()}]
    ts_n = [n for _, n in _norm_words(" ".join(x["text"] for x in segs))]
    full_n = [n for _, n in full]
    max_missing = int((first_start + 1.0) * MAX_WORDS_PER_S)
    # Anchor on the first 4 timed words; if the timed pass opened with a few misheard words,
    # slide the anchor up to 8 words in (measured: 1 of 14 lost openings started that way).
    for k in range(0, min(9, max(1, len(ts_n) - 3))):
        head = ts_n[k:k + 4]
        for i in range(0, min(len(full_n) - len(head), max_missing + k) + 1):
            if full_n[i:i + len(head)] == head:
                if i > k:
                    missing = " ".join(w for w, _ in full[:i - k]).strip()
                    segs = [{"start": 0.0, "end": round(first_start, 2), "text": missing}] + segs
                return segs
    return segs


def _wav_head(wav_path, seconds):
    """Write the first `seconds` of a WAV to a temp file and return its path."""
    import tempfile
    with wave.open(wav_path) as w:
        params = w.getparams()
        frames = w.readframes(int(seconds * w.getframerate()))
    fd, out = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    with wave.open(out, "wb") as o:
        o.setparams(params)
        o.writeframes(frames)
    return out


SHORT_FILE_S = 20.0     # an empty timed pass on a file this short may be a lost opening
LATE_START_S = 1.5      # first timed word later than this = possibly lost opening
MAX_WORDS_PER_S = 4.0   # fast speech is ~3 words/s; caps how much text a gap can hold


def get_parakeet():
    """Lazy ASR sidecar (transcription/streaming, on the ANE). Diarization goes to get_parakeet_diar()
    so the two run on separate processes + compute units and never block each other."""
    global _parakeet_singleton
    with _parakeet_lock:
        if _parakeet_singleton is None:
            _parakeet_singleton = ParakeetEngine(role="asr")
        return _parakeet_singleton


def get_parakeet_diar():
    """Lazy DIARIZATION sidecar — a SECOND process pinned to GPU/Metal (HEED_DIAR_CU=gpu) so the
    diarizer runs in parallel with ASR on the ANE. Used for live /diar/live AND post-stop /diarize."""
    global _parakeet_diar_singleton
    with _parakeet_lock:
        if _parakeet_diar_singleton is None:
            _parakeet_diar_singleton = ParakeetEngine(role="diar", diar_cu="gpu")
        return _parakeet_diar_singleton


def _engine_override():
    """Explicit engine pick, precedence env > ~/.heed-app/overrides.json. Used by the fallback flow:
    when Parakeet is broken, `create-heed fallback` writes HEED_ENGINE=mlx so the server stops trying it."""
    val = os.environ.get("HEED_ENGINE")
    if not val:
        try:
            with open(os.path.join(os.path.expanduser("~"), ".heed-app", "overrides.json")) as f:
                val = json.load(f).get("engine")
        except Exception:
            val = None
    return val if val in ("parakeet", "mlx", "ctranslate2") else None


def select_engine_kind(device_cfg=None):
    """Apple Silicon with the Parakeet sidecar built → 'parakeet'; else mlx; else ctranslate2.
    An explicit override (HEED_ENGINE / overrides.json) wins when its engine is actually available."""
    override = _engine_override()
    if override == "parakeet" and parakeet_available():
        return "parakeet"
    if override == "mlx" and mlx_available():
        return "mlx"
    if override == "ctranslate2":
        return "ctranslate2"
    if parakeet_available():
        return "parakeet"
    if mlx_available():
        return "mlx"
    return "ctranslate2"


def make_engine(model_name, device_cfg):
    """Build the fastest engine for this machine running `model_name`."""
    kind = select_engine_kind(device_cfg)
    if kind == "parakeet":
        return get_parakeet()  # shared singleton; model_name ignored (Parakeet is one model)
    if kind == "mlx":
        return MLXEngine(model_name)
    device = device_cfg.get("whisper", "cpu")
    if device == "cuda":
        compute_type = cuda_compute_type(device_cfg.get("gpu_name"))
        print(f"[heed] CUDA compute type: {compute_type} ({device_cfg.get('gpu_name') or 'unknown GPU'})", flush=True)
    else:
        compute_type = "int8"
    return CTranslate2Engine(model_name, device=device, compute_type=compute_type)


# NVIDIA GPUs without tensor cores, where CTranslate2's float16 path is slow. Measured on a
# GTX 1650 (Dec 2026, 120 s clip, beam 5): float16 base 19x / small 7x / medium 2.6x real-time,
# int8_float16 base 44x / small 18x / medium 7x, same transcript (within ~3 % of words), less VRAM.
# GTX 16xx and MX 4xx/5xx are Turing chips with the tensor cores removed; pre-Volta cards
# (compute capability < 7.0) have none either and CTranslate2 does not offer float16 there.
_NO_TENSOR_CORE_GPU = re.compile(r"\bGTX\s*16\d\d|\bMX\s*[45]\d\d", re.IGNORECASE)


def _cuda_supported_types():
    try:
        import ctranslate2
        return set(ctranslate2.get_supported_compute_types("cuda"))
    except Exception:
        return None  # unknown: let CTranslate2 fall back on its own


def cuda_compute_type(gpu_name, supported=None):
    """Pick the CTranslate2 compute type for this NVIDIA GPU.

    Override with HEED_CUDA_COMPUTE_TYPE (e.g. float16, int8_float16, int8, float32).
    Tensor-core GPUs keep float16; GPUs without them get int8_float16 (2-4x faster there).
    """
    forced = os.environ.get("HEED_CUDA_COMPUTE_TYPE", "").strip()
    if forced:
        return forced
    if supported is None:
        supported = _cuda_supported_types()
    slow_fp16 = bool(_NO_TENSOR_CORE_GPU.search(str(gpu_name or "")))
    if supported is not None and "float16" not in supported:
        slow_fp16 = True  # pre-Volta: no usable float16 at all
    prefs = ["int8_float16", "int8", "float32"] if slow_fp16 else ["float16", "int8_float16", "float32"]
    if supported is None:
        return prefs[0]
    for ct in prefs:
        if ct in supported:
            return ct
    return "float32"


# --- Cohere Transcribe 2 Nano: opt-in post-stop engine for NVIDIA GPUs -------------------------
# HEED_ENGINE=cohere-nano swaps ONLY the final (post-stop / file-upload) model; live keeps
# faster-whisper. Measured Dec 2026 on a GTX 1650 (fp16, 1 GB weights): MLS Spanish test (120 clips,
# 20 speakers) WER 3.4 % vs faster-whisper small 8.3 % and large-v3 4.5 %, at ~17x real time.
# It needs transformers>=5.27 (not in requirements: install it by hand to try it). Anything it
# can't do (no CUDA, no transformers, a language outside its 14, a runtime error) goes to the
# faster-whisper model it wraps, so turning the flag on can never make transcription fail.
COHERE_REPOS = {"cohere-nano": "CohereLabs/cohere-transcribe-2.0-nano"}
COHERE_LANGUAGES = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
_SR = 16000


def cohere_requested():
    """The Cohere variant named by HEED_ENGINE, or None (the default: flag off)."""
    val = os.environ.get("HEED_ENGINE", "").strip()
    return val if val in COHERE_REPOS else None


def _read_wav_16k_mono(path):
    import numpy as np
    with wave.open(path) as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2 or sr != _SR:
        raise ValueError(f"expected 16 kHz 16-bit WAV, got {sr} Hz / {8 * width}-bit")
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a


def split_windows(audio, window_s, search_s=5.0, frame=_SR // 50):
    """Cut audio into windows of at most window_s seconds, each cut at the quietest 20 ms frame of
    its last search_s seconds. Returns [(start_sample, end_sample)], contiguous, covering it all."""
    import numpy as np
    n, size, search = len(audio), int(window_s * _SR), int(search_s * _SR)
    out, i = [], 0
    while n - i > size:
        lo, hi = i + size - search, i + size
        seg = audio[lo:hi]
        k = len(seg) // frame
        if k:
            energy = (seg[: k * frame].reshape(k, frame) ** 2).sum(axis=1)
            cut = lo + int(np.argmin(energy)) * frame
        else:
            cut = hi
        cut = max(i + frame, cut)
        out.append((i, cut))
        i = cut
    if i < n or not out:
        out.append((i, n))
    return out


def merge_aligned_words(chunks, unaligned=(), offset=0.0):
    """Cohere's aligner returns timed words plus `unaligned_words` (each with its `index` among
    all words). Put the untimed ones back in place, timed at their neighbor, so no text is lost."""
    words = [{"start": float(c["timestamp"][0]) + offset, "end": float(c["timestamp"][1]) + offset,
              "text": c["text"].strip()} for c in chunks]
    for u in sorted(unaligned or (), key=lambda u: u.get("index", 1 << 30)):
        pos = min(int(u.get("index", len(words))), len(words))
        t = words[pos - 1]["end"] if pos > 0 else (words[0]["start"] if words else offset)
        words.insert(pos, {"start": t, "end": t, "text": str(u.get("text", "")).strip()})
    return [w for w in words if w["text"]]


class CohereEngine:
    """Cohere Transcribe 2 (transformers, CUDA fp16) with word timestamps for diarization.

    Long audio is processed in windows (default 140 s = 4 of the model's 35 s chunks): the processor
    batches every chunk of its input at once, so a 30 min file asked for 3 GB more VRAM and ran out
    of memory on a 4 GB card. Each window's word times are shifted by its start sample.
    """

    kind = "cohere"

    def __init__(self, fallback, variant="cohere-nano", device="cuda", window_s=None):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self._torch = torch
        self.fallback = fallback
        self.model_name = variant
        self.repo = COHERE_REPOS[variant]
        self.window_s = float(window_s or os.environ.get("HEED_COHERE_WINDOW_S", 140))
        self.proc = AutoProcessor.from_pretrained(self.repo)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(self.repo, dtype=dtype).to(device).eval()

    def _language(self, audio, language):
        if language:
            return language
        detect = getattr(getattr(self.fallback, "model", None), "detect_language", None)
        if detect is None:
            return None
        try:
            return detect(audio=audio[: 30 * _SR])[0]
        except Exception:
            return None

    def _window_words(self, audio, lang, offset):
        torch = self._torch
        inp = self.proc.apply_transcription_request(audio, language=lang)
        idx = inp["audio_chunk_index"]
        inp = inp.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inp, return_alignment_logits=True)
        texts = self.proc.decode(out.sequences, skip_special_tokens=True)
        ts = self.proc.align_word_timestamps(texts, out.alignment_logits, inp["attention_mask"],
                                             language=lang, audio_chunk_index=idx)[0]
        return merge_aligned_words(ts.get("chunks", []), ts.get("unaligned_words", []), offset)

    def transcribe(self, wav_path, language=None, **opts):
        try:
            audio = _read_wav_16k_mono(wav_path)
            lang = self._language(audio, language)
        except Exception as e:
            print(f"[heed] Cohere: cannot read {os.path.basename(wav_path)} ({str(e)[:80]}); using faster-whisper", flush=True)
            return self.fallback.transcribe(wav_path, language=language, **opts)
        if lang not in COHERE_LANGUAGES:
            return self.fallback.transcribe(wav_path, language=language, **opts)
        if len(audio) < _SR // 4 or float(abs(audio).max(initial=0.0)) < 1e-4:
            return iter([]), _Info(lang)  # silence / empty channel
        try:
            words = []
            for a, b in split_windows(audio, self.window_s):
                words += self._window_words(audio[a:b], lang, a / _SR)
        except Exception as e:
            print(f"[heed] Cohere failed ({str(e)[:100]}); using faster-whisper for this file", flush=True)
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass
            return self.fallback.transcribe(wav_path, language=language, **opts)
        try:
            self._torch.cuda.empty_cache()  # hand cached VRAM back so live faster-whisper keeps room
        except Exception:
            pass
        segs = [_Seg(s["start"], s["end"], s["text"]) for s in words_to_segments(words)]
        return iter(segs), _Info(lang)


def maybe_wrap_cohere(engine, device_cfg, warmup_path=None):
    """With HEED_ENGINE=cohere-nano on a CUDA machine, return a CohereEngine that falls back to
    `engine`; otherwise (flag off, no CUDA, missing deps, load error) return `engine` unchanged."""
    variant = cohere_requested()
    if not variant:
        return engine
    if (device_cfg or {}).get("whisper") != "cuda":
        print(f"[heed] HEED_ENGINE={variant} needs an NVIDIA GPU; keeping faster-whisper", flush=True)
        return engine
    try:
        eng = CohereEngine(engine, variant)
        if warmup_path:
            list(eng.transcribe(warmup_path, language="en")[0])
        print(f"[heed] Final model: {variant} (Cohere, CUDA fp16); live stays faster-whisper", flush=True)
        return eng
    except Exception as e:
        print(f"[heed] HEED_ENGINE={variant} unavailable ({str(e)[:100]}); keeping faster-whisper", flush=True)
        return engine
