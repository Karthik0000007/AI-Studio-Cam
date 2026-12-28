# AI system card

Which models AI Studio Cam uses, how good they are and where they fail.

## Purpose

The app helps one person find things on their own desk or in their own room: "When did I last see my
phone?" It is an aid to memory, not evidence.

**Do not use it** to identify or monitor people, for security or safety, or for decisions about
anyone. It has not been tested for any of these.

## Models

All of them run on your computer. None was trained or changed for this project, and none learns from
your pictures. [`models/manifest.toml`](../models/manifest.toml) has the exact source and checksum
of each file.

| Task | Model and version | IDs in the manifest | Licence |
|---|---|---|---|
| Finding objects, default | YOLOX-S by Megvii, release 0.1.1rc0 | `yolox_s` | Apache-2.0 |
| Finding objects, faster | YOLOX-Tiny by Megvii, release 0.1.1rc0 | `yolox_tiny` | Apache-2.0 |
| Finding faces, to pixelate them | YuNet, March 2023, from OpenCV Zoo | `yunet` | MIT |
| Comparing pictures with words | SigLIP2 base, patch 16, 224 px by Google, converted by onnx-community. Images fp16, text int8 | `siglip2_vision`, `siglip2_text`, `siglip2_tokenizer` | Apache-2.0 |
| English speech, optional | Whisper base.en by OpenAI, int8, converted by sherpa-onnx | `whisper_encoder`, `whisper_decoder`, `whisper_tokens` | MIT |
| Japanese speech, optional | ReazonSpeech k2 v2 by Reazon, int8 | `reazon_encoder`, `reazon_decoder`, `reazon_joiner`, `reazon_tokens` | Apache-2.0 |

Questions are understood with fixed rules and a word list, not with a language model. So the app does
not invent answers, but it understands only certain kinds of questions.

## Measured quality

The methods, more numbers and their limits are in [EVALUATION.md](EVALUATION.md). Speed is in
[BENCHMARKS.md](BENCHMARKS.md).

| What | Result | Measured on |
|---|---|---|
| `yolox_s` finds an object and names it correctly | 75% of detections are right, 56% of objects are found | 500 public photos (COCO) |
| `yolox_tiny`, the same | 76% are right, 45% are found | The same photos |
| The right picture is among the first 5, English sentence | 95% | 500 public photos with captions |
| The right picture is among the first 5, Japanese sentence | 60% | The same photos |
| A spoken request has the right effect, English | 21 of 21, and 57 of 63 with strong noise | Synthetic voices |
| A spoken request has the right effect, Japanese | 21 of 21, and 63 of 63 with strong noise | Synthetic voices |
| YuNet finds faces | Average precision 0.88 (easy), 0.87 (medium), 0.75 (hard) | WIDER FACE, **reported by its authors**, not by us |

**Not measured:** photos of real desks, dim and backlit rooms, real speakers and accents, how many
faces are missed in practice, and whether faces are missed more often for some groups of people.

## Known failures

- **Objects are missed**, above all small and half-covered ones. "Not seen" does not mean "was not
  there".
- **Only 80 kinds of objects** are known. A notebook or a pen can only be found by description.
- **Your phone and another phone are the same** to the app. It knows kinds of objects, not whose
  they are.
- **Search by description always finds something**, even if nothing fits. Such results are marked
  "Unlikely match". The limit for that comes from public photos and is provisional.
- **Japanese descriptions work less well** than English ones. Questions about known objects are not
  affected, because they use the detected objects.
- **Faces are missed**, see [privacy design](PRIVACY_DESIGN.md#limits).
- **Speech models invent words in silence.** The app does not ask them if nobody spoke.
- The training data of these models comes mostly from the internet. They can be worse for things
  that are rare there, and SigLIP2 can link pictures of people to stereotypes. Do not search for
  the character or origin of people.

## How people stay in control

- The camera, saving and masking are switches of the user. A sign on every page shows the state.
- An answer comes with its pictures and times, so that you can check it. It says whether an object was
  detected or only looks similar.
- Nothing happens automatically because of an answer. Only a button can delete, never the voice.

## AI Guidelines for Business

This table relates the design to the ten common principles of the
[AI Guidelines for Business Ver. 1.2](https://www.soumu.go.jp/main_content/001099163.pdf)
(AI事業者ガイドライン, MIC and METI, 31 March 2026). The guidelines are for businesses that develop,
provide or use AI. This is a personal project, so the table is a voluntary self-assessment. It has not
been checked by anyone else.

| Principle | In this project | What is missing |
|---|---|---|
| 1. Human-centric (人間中心) | An aid that shows its evidence. The user decides about camera, saving and deletion | |
| 2. Safety (安全性) | If a part fails, the others keep working and the app says what is wrong. Not for safety-critical use | One hour with a real camera |
| 3. Fairness (公平性) | English and Japanese are measured separately, and the gap is published | Whether faces are missed more often for some groups |
| 4. Privacy (プライバシー保護) | Local only, saving off by default, faces pixelated, automatic deletion. See [privacy design](PRIVACY_DESIGN.md) | Encryption |
| 5. Security (セキュリティ確保) | Refuses other websites, verifies models. See [threat model](THREAT_MODEL.md) | Protection from other users of the computer |
| 6. Transparency (透明性) | Models, sources, licences, measured quality and failures are published here | |
| 7. Accountability (アカウンタビリティ) | [Decision records](ADR/0001-rebuild-scope.md), tests and measurements are public and repeatable | An independent review |
| 8. Education and literacy (教育・リテラシー) | The app explains saving and its limits before it is turned on, in both languages | |
| 9. Fair competition (公正競争確保) | Open models with permissive licences. All memories can be exported in open formats | |
| 10. Innovation (イノベーション) | Open source under the MIT licence. Models can be exchanged, and the scripts to compare them are included | |
