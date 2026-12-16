"""Tests for engines.parakeet_timed_segments (lost-opening guard). No sidecar needed.

Run: `python packages/transcription/test_parakeet_segments.py` or pytest.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import engines  # noqa: E402

FULL = "And of having nothing to do. Once or twice she peeped. So she was considering in her own mind."


class FakeAsr:
    """transcribe_ts drops the opening (as FluidAudio 0.15.3 does on some files)."""

    def __init__(self, ts_words, full=FULL):
        self.ts_words = ts_words
        self.full = full

    def transcribe_ts(self, wav_path, language=None):
        toks = [{"t": " " + w, "s": 5.0 + i * 0.3, "e": 5.2 + i * 0.3} for i, w in enumerate(self.ts_words)]
        return {"text": " ".join(self.ts_words), "tokens": toks}

    def transcribe(self, wav_path, language=None, **opts):
        return iter([engines._Seg(0.0, 9.0, self.full)]), engines._Info(language)


def words(segs):
    return " ".join(s["text"] for s in segs).split()


def test_recovers_lost_opening():
    segs = engines.parakeet_timed_segments(FakeAsr(["'", "So", "she", "was", "considering", "in", "her", "own", "mind."]), "x.wav")
    assert segs[0]["start"] == 0.0 and segs[0]["end"] == 5.0
    assert segs[0]["text"].startswith("And of having nothing to do.")
    assert segs[0]["text"].endswith("peeped.")
    assert len([w for w in words(segs) if w != "'"]) == len(FULL.split())


def test_complete_timed_pass_is_untouched():
    segs = engines.parakeet_timed_segments(FakeAsr(FULL.split()), "x.wav")
    assert segs[0]["start"] == 5.0
    assert len(words(segs)) == len(FULL.split())


def test_empty_timed_pass_falls_back_to_one_shot(monkeypatch=None):
    orig = engines._wav_duration
    engines._wav_duration = lambda p: 9.0
    try:
        segs = engines.parakeet_timed_segments(FakeAsr([]), "x.wav")
    finally:
        engines._wav_duration = orig
    assert segs == [{"start": 0.0, "end": 9.0, "text": FULL}]


if __name__ == "__main__":
    n = 0
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"ok  {k}")
    print(f"{n} passed")
