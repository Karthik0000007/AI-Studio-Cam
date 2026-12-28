# ADR 0002: Encoder for search by meaning

- Status: provisional, until the own set is measured
- Date: 2026-12-27

## Context

Search by meaning needs a model that places pictures and sentences in one vector space. Two
candidates have a permissive licence and run on ONNX Runtime: SigLIP2 base (Apache-2.0,
multilingual) and clip-japanese-base-v2 by LY Corporation (Apache-2.0, Japanese).

## Decisions

1. **SigLIP2 is used for now.** Ready-made ONNX files exist, so `aisc models fetch` can
   download and verify them. The final choice follows the rule in
   [EVALUATION.md](../EVALUATION.md), which was written before measuring and applies to the
   owner's photos.
2. **The image model is fp16 and the text model int8.** The int8 image model lost almost half
   of the first-place hits.
3. **`sentencepiece` splits text into tokens** instead of the `tokenizers` package. It gives
   the same tokens, has no dependencies of its own, and treats a typed control tag such as
   `<eos>` as plain text. `tokenizers` would install a networking library.
4. **LY's model is only an evaluation candidate.** Its repository contains Python code, which
   was read before it was run, at commit `20189a7374da156cb0fdaff7066f7c670558cc60`. The export
   needs PyTorch, which is in the development-only group `ly-clip`.

## Consequences

- If LY's model is chosen for Japanese, its exported ONNX files need a place to be downloaded
  from, because the original repository has none.
- Vectors of different encoders cannot be compared. The database stores the encoder with each
  vector, so another encoder can be added without losing memories.
