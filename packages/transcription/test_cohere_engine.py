"""Tests for the opt-in Cohere post-stop engine (HEED_ENGINE=cohere-nano).

Runs anywhere, no GPU and no transformers needed (fake processor/model):
`python packages/transcription/test_cohere_engine.py` or pytest.
"""
import os
import struct
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import engines  # noqa: E402


class _Env:
    def __init__(self, value):
        self.value, self.old = value, None

    def __enter__(self):
        self.old = os.environ.get("HEED_ENGINE")
        if self.value is None:
            os.environ.pop("HEED_ENGINE", None)
        else:
            os.environ["HEED_ENGINE"] = self.value

    def __exit__(self, *a):
        if self.old is None:
            os.environ.pop("HEED_ENGINE", None)
        else:
            os.environ["HEED_ENGINE"] = self.old


def _wav(samples):
    path = tempfile.mktemp(suffix=".wav")
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack("<" + "h" * len(pcm), *pcm.tolist()))
    return path


class _FallbackEngine:
    kind = "ctranslate2"

    def __init__(self):
        self.calls = []

    def transcribe(self, wav_path, language=None, **opts):
        self.calls.append(language)
        return iter([engines._Seg(0.0, 1.0, "fallback")]), engines._Info(language or "en")


class _Batch(dict):
    def to(self, *a, **k):
        return self


class _FakeProc:
    """Every window yields the words 'hello world.' at 0.5-1.0 s and 1.0-1.5 s of that window."""

    def __init__(self):
        self.window_lengths = []

    def apply_transcription_request(self, audio, language=None):
        self.window_lengths.append(len(audio) / 16000)
        return _Batch(audio_chunk_index=[(0, None)], attention_mask=None)

    def decode(self, seqs, skip_special_tokens=True):
        return ["hello world."]

    def align_word_timestamps(self, texts, logits, mask, language=None, audio_chunk_index=None):
        return [{"chunks": [{"text": "hello", "timestamp": (0.5, 1.0)},
                            {"text": "world.", "timestamp": (1.0, 1.5)}], "unaligned_words": []}]


class _FakeModel:
    device, dtype = "cpu", None

    def __init__(self, fail=False):
        self.fail = fail

    def generate(self, **k):
        if self.fail:
            raise RuntimeError("CUDA out of memory")
        return type("Out", (), {"sequences": None, "alignment_logits": None})()


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeTorch:
    inference_mode = staticmethod(lambda: _NoGrad())
    cuda = type("C", (), {"empty_cache": staticmethod(lambda: None)})


def _engine(fail=False, window_s=140):
    eng = object.__new__(engines.CohereEngine)
    eng._torch, eng.fallback, eng.model_name = _FakeTorch, _FallbackEngine(), "cohere-nano"
    eng.window_s, eng.proc, eng.model = window_s, _FakeProc(), _FakeModel(fail)
    return eng


def _speech(seconds):
    t = np.arange(int(seconds * 16000)) / 16000
    return 0.3 * np.sin(2 * np.pi * 220 * t)


def test_flag_is_off_by_default():
    with _Env(None):
        assert engines.cohere_requested() is None
    with _Env("cohere-nano"):
        assert engines.cohere_requested() == "cohere-nano"
    with _Env("mlx"):
        assert engines.cohere_requested() is None


def test_flag_does_not_change_the_engine_pick():
    with _Env(None):
        base = engines.select_engine_kind({})
    with _Env("cohere-nano"):
        assert engines.select_engine_kind({}) == base


def test_wrap_is_a_no_op_without_flag_or_without_cuda():
    fw = _FallbackEngine()
    with _Env(None):
        assert engines.maybe_wrap_cohere(fw, {"whisper": "cuda"}) is fw
    with _Env("cohere-nano"):
        assert engines.maybe_wrap_cohere(fw, {"whisper": "cpu"}) is fw


def test_wrap_keeps_faster_whisper_when_cohere_cannot_load():
    fw = _FallbackEngine()
    real = engines.CohereEngine

    class Boom:
        def __init__(self, *a, **k):
            raise ImportError("No module named 'transformers'")

    engines.CohereEngine = Boom
    try:
        with _Env("cohere-nano"):
            assert engines.maybe_wrap_cohere(fw, {"whisper": "cuda"}) is fw
    finally:
        engines.CohereEngine = real


def test_split_windows_covers_audio_and_cuts_at_silence():
    audio = _speech(400)
    audio[int(137.0 * 16000):int(137.4 * 16000)] = 0.0  # a pause inside the search span of window 1
    w = engines.split_windows(audio, 140)
    assert w[0][0] == 0 and w[-1][1] == len(audio)
    assert all(a[1] == b[0] for a, b in zip(w, w[1:])), "windows must be contiguous"
    assert all((b - a) <= 140 * 16000 for a, b in w)
    assert 137.0 <= w[0][1] / 16000 <= 137.4, w[0]
    assert engines.split_windows(_speech(10), 140) == [(0, 160000)]


def test_unaligned_words_are_kept_in_place():
    chunks = [{"text": "uno", "timestamp": (0.0, 0.4)}, {"text": "tres", "timestamp": (1.0, 1.4)}]
    words = engines.merge_aligned_words(chunks, [{"text": "dos", "index": 1}], offset=10.0)
    assert [w["text"] for w in words] == ["uno", "dos", "tres"]
    assert words[0]["start"] == 10.0 and words[1]["start"] == 10.4 and words[2]["end"] == 11.4


def test_long_audio_is_windowed_with_absolute_times():
    eng = _engine(window_s=140)
    segs, info = eng.transcribe(_wav(_speech(300)), language="es")
    segs = list(segs)
    assert info.language == "es"
    assert len(eng.proc.window_lengths) == 3 and max(eng.proc.window_lengths) <= 140
    starts = [s.start for s in segs]
    assert starts == sorted(starts) and starts[0] == 0.5
    assert len(starts) == 3 and starts[-1] > 265, starts  # the last window's words are shifted by its start
    assert all(s.text == "hello world." for s in segs)


def test_unsupported_language_goes_to_faster_whisper():
    eng = _engine()
    segs, _ = eng.transcribe(_wav(_speech(5)), language="ru")
    assert [s.text for s in segs] == ["fallback"] and eng.fallback.calls == ["ru"]


def test_silence_returns_no_segments():
    eng = _engine()
    segs, info = eng.transcribe(_wav(np.zeros(8000)), language="en")
    assert list(segs) == [] and info.language == "en" and eng.fallback.calls == []


def test_runtime_error_falls_back_for_that_file():
    eng = _engine(fail=True)
    segs, _ = eng.transcribe(_wav(_speech(5)), language="en")
    assert [s.text for s in segs] == ["fallback"]


def test_whisper_options_are_accepted():
    eng = _engine()
    segs, _ = eng.transcribe(_wav(_speech(5)), language="en", condition_on_previous_text=False)
    assert list(segs)


if __name__ == "__main__":
    n = 0
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"ok  {k}")
    print(f"{n} passed")
