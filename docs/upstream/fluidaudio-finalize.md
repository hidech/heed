# DRAFT (not filed): `AsrManager.transcribe` (v3) returns nothing for the first ~10-20 s of some English files

Status: draft for https://github.com/FluidInference/FluidAudio/issues. Not published yet; needs owner approval.

## Summary

With `AsrModels.downloadAndLoad(version: .v3)` and `AsrManager.transcribe(_:decoderState:language:)`,
some English files come back with their opening missing. The rest of the file decodes fine.
The same audio placed later in a file decodes fine. `UnifiedAsrManager` (English) reads the
opening correctly.

## Environment

- FluidAudio 0.15.3 (revision 3c6e79f1d74411cae1f3daf50260dd19a585dc2d), Swift Package Manager
- Apple M5 MacBook Air, 16 GB, macOS (December 2026)
- Model: Parakeet TDT 0.6b v3 (CoreML), loaded with `AsrModels.downloadAndLoad(version: .v3)`

## Minimal repro

Audio: 30 s from LibriVox "Alice's Adventures in Wonderland", chapter 1 (public domain,
https://archive.org/details/alice_in_wonderland_librivox), 16 kHz mono PCM. The clip starts
mid-sentence at "...and of having nothing to do. Once or twice she peeped into the book...".

```swift
let models = try await AsrModels.downloadAndLoad(version: .v3)
let asr = AsrManager(config: ASRConfig(melChunkContext: false, dualDecodeArbitration: false))
try await asr.loadModels(models)
let samples = try AudioConverter().resampleAudioFile(path: "clip30.wav")
var state = try TdtDecoderState()
let result = try await asr.transcribe(samples, decoderState: &state, language: .english)
print(result.text)                          // starts at "So she was considering..." (~12 s in)
print(result.tokenTimings?.first?.startTime) // 11.92
```

## Measurements

| Input | Words returned | First token | Expected |
|---|---|---|---|
| 30 s clip | 64 | 11.92 s | ~102 words from 0 s |
| First 14 s of the clip only | 0 | none | ~45 words |
| First 20 s of the clip | 27 | 11.92 s | ~65 words |
| Same clip with 2 s of silence prepended | 64 | 13.92 s | ~102 words |
| Same clip with 8 s of silence prepended | 96 | 10.0 s | ~102 words |
| Same clip with 15 s of silence prepended | 57 | 22.48 s | ~102 words |
| Clip reordered (12-30 s, then 0-12 s) | 101 | 0.24 s | ~102 words |
| Clip starting at 3 s (11 s long) | 38 | 0.16 s | ~38 words |
| `UnifiedAsrManager.transcribe` on the 30 s clip | 102 | n/a | ~102 words |

- All four combinations of `melChunkContext` and `dualDecodeArbitration` give the same loss
  (64 words on the 30 s clip; `melChunkContext: true` loses slightly more: 54).
- `language: nil` (auto) behaves the same as `.english`.
- How common, English: 14 of 60 LibriVox clips (12 books, 12 readers, 48 x 30 s and 12 x 120 s,
  cut at different points) lose their opening. Criteria: first token 3 s or more in, and 8 or more
  words fewer than `UnifiedAsrManager`. 10 of the 12 readers are affected. Median loss: 32 words;
  median first token: 12 s. 30 s clips: 12 of 48; 120 s clips: 2 of 12.
- Not reproduced in Spanish: 21 clips (30 s and 120 s, three LibriVox chapters, two readers)
  all start at the first spoken word.
- Seen once more in a synthetic file: the 30 s clip looped 4 times lost about 10 words at each
  loop seam. We have not seen this on unedited audio.

## Workaround we use

When the first timed token starts late (> 1.5 s), we run `UnifiedAsrManager` on the opening and
prepend the words that the timed pass is missing. It restores 10 of the 14 English failures
above (two more come within 8 words). This only works for English.

## Questions

1. Is this a known issue with the v3 batch path at the start of a file?
2. Is there a config that keeps the opening while still returning `tokenTimings`?
