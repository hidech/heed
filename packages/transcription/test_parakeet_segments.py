"""Tests for engines.parakeet_timed_segments (lost-opening guard). No sidecar needed.

Run: `python packages/transcription/test_parakeet_segments.py` or pytest.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import engines  # noqa: E402

OPENING = "And of having nothing to do. Once or twice she peeped."
REST = "So she was considering in her own mind."
FULL = OPENING + " " + REST


class FakeAsr:
    """transcribe_ts can drop the opening (as FluidAudio 0.15.3 does on some files).
    One-shot returns `head_text` (the guard only one-shots the opening of the file)."""

    def __init__(self, ts_words, head_text=FULL, first_s=5.0):
        self.ts_words, self.head_text, self.first_s = ts_words, head_text, first_s

    def transcribe_ts(self, wav_path, language=None):
        toks = [{"t": " " + w, "s": self.first_s + i * 0.3, "e": self.first_s + 0.2 + i * 0.3}
                for i, w in enumerate(self.ts_words)]
        return {"text": " ".join(self.ts_words), "tokens": toks}

    def transcribe(self, wav_path, language=None, **opts):
        return iter([engines._Seg(0.0, 9.0, self.head_text)]), engines._Info(language)


def run(asr, dur=9.0):
    orig = engines._wav_duration, engines._wav_head
    engines._wav_duration = lambda p: dur
    engines._wav_head = lambda p, s: p
    try:
        return engines.parakeet_timed_segments(asr, "x.wav")
    finally:
        engines._wav_duration, engines._wav_head = orig


def words(segs):
    return [w for w in " ".join(s["text"] for s in segs).split() if w != "'"]


def test_recovers_lost_opening():
    segs = run(FakeAsr(["'"] + REST.split()))
    assert (segs[0]["start"], segs[0]["end"]) == (0.0, 5.0)
    assert segs[0]["text"] == OPENING
    assert words(segs) == FULL.split()


def test_recovers_opening_of_a_long_meeting():
    # ~2000 timed words: a ratio test (lost / total) would never fire here.
    long_rest = REST.split() + ["word%d" % i for i in range(2000)]
    segs = run(FakeAsr(long_rest, head_text=OPENING + " " + " ".join(long_rest[:12])), dur=1800.0)
    assert segs[0]["text"] == OPENING
    assert len(words(segs)) == len(OPENING.split()) + len(long_rest)


def test_on_time_start_is_untouched_without_one_shot():
    class NoOneShot(FakeAsr):
        def transcribe(self, *a, **k):
            raise AssertionError("one-shot must not run when the opening is there")
    segs = run(NoOneShot(FULL.split(), first_s=0.2))
    assert words(segs) == FULL.split()


def test_late_start_but_nothing_lost_is_untouched():
    segs = run(FakeAsr(FULL.split()))  # silence before speech: first word late, opening intact
    assert segs[0]["start"] == 5.0 and words(segs) == FULL.split()


def test_repeated_phrase_never_pulls_later_text():
    # The timed pass starts with a phrase that the one-shot head only has much later
    # (models disagree on the opening): cap by speakable words in the gap, add nothing.
    rep = "thank you all for coming"
    head = " ".join(["filler%d" % i for i in range(60)]) + " " + rep
    segs = run(FakeAsr(rep.split() + REST.split(), head_text=head, first_s=2.0))
    assert words(segs) == rep.split() + REST.split()


def test_empty_short_file_falls_back_to_one_shot():
    segs = run(FakeAsr([]), dur=9.0)
    assert segs == [{"start": 0.0, "end": 9.0, "text": FULL}]


def test_empty_long_file_stays_empty():
    # e.g. an echo-cleaned mic channel: no words means silence, never re-add text.
    class NoOneShot(FakeAsr):
        def transcribe(self, *a, **k):
            raise AssertionError("one-shot must not run on a long silent file")
    assert run(NoOneShot([]), dur=600.0) == []


if __name__ == "__main__":
    n = 0
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"ok  {k}")
    print(f"{n} passed")
