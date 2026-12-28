# Evaluation

How well the app finds pictures, measured. The numbers between the marker comments are
written by the scripts. Do not edit them by hand.

## Search by meaning

### Method

- **Task:** find the picture that a sentence describes, among all pictures of the set.
- **Public set:** 500 images of COCO val2017, chosen by a fixed rule. The English queries are
  COCO captions and the Japanese queries are [STAIR Captions](http://captions.stair.center/)
  (CC BY 4.0), one per image. The images are downloaded when needed and are not in this
  repository, because many of their licences do not allow that.
- **Own set:** photos of desks without people, with 20 English and 20 Japanese queries.
  **Not measured yet.** It needs at least 60 photos by the project owner.
- **Recall@k:** the share of queries with a right picture among the first k results.
  **MRR:** the mean of 1 divided by the position of the first right picture.
- **`weak` below:** the similarity that best separates right pictures from others on one half
  of the queries. "Relevant above" and "Others below" are measured on the other half.

```shell
uv run aisc models fetch
uv run --group ly-clip python scripts/export_ly_clip.py ONNX_FOLDER
uv run python scripts/eval_retrieval.py --data DATA_FOLDER --ly-clip ONNX_FOLDER
```

Add `--own evaluation-photos` to include the own set, whose queries belong in
[own_queries.toml](evaluation/own_queries.toml).

<!-- begin retrieval -->
### Public set

| Encoder | Language | Queries | Recall@1 | Recall@5 | MRR |
|---|---|---|---|---|---|
| `siglip2-base-patch16-224-fp16-int8` | en | 500 | 0.730 | 0.948 | 0.825 |
| `siglip2-base-patch16-224-fp16-int8` | ja | 500 | 0.316 | 0.604 | 0.449 |
| `clip-japanese-base-v2-int8` | en | 500 | 0.502 | 0.806 | 0.634 |
| `clip-japanese-base-v2-int8` | ja | 500 | 0.690 | 0.922 | 0.787 |

| Encoder | Image p50 / p95 | Text p50 / p95 | Peak RAM of the measuring process | `weak` below | Relevant above | Others below |
|---|---|---|---|---|---|---|
| `siglip2-base-patch16-224-fp16-int8` | 106 / 123 ms | 20 / 26 ms | 1075 MB | 0.065 | 94% | 95% |
| `clip-japanese-base-v2-int8` | 99 / 118 ms | 10 / 22 ms | 584 MB | 0.272 | 95% | 96% |

Measured on 12th Gen Intel(R) Core(TM) i5-12500H (12 cores, 16 threads), 8 GB RAM, Windows 11.
<!-- end retrieval -->

### What this shows

- Each model is clearly better in one language. SigLIP2 leads in English, and LY Corporation's
  model leads in Japanese by a wide margin.
- These sentences describe photos in general, not desks, and they are longer than what people
  type into a search box. So the numbers compare models, but do not predict how the app
  performs on your memories.
- Queries about the 80 classes that the detector knows, such as cup or laptop, use its
  detections first and depend less on these numbers.

### Decision rule, written before measuring

Choose the encoder with the higher average of English and Japanese Recall@5 **on the own set**,
if the app stays below 1.5 GB of memory. If each wins one language by 0.10 or more, support both
and let the language of the user choose. Until the own set exists, the app uses SigLIP2, and
its `weak` threshold comes from the public set. See
[ADR 0002](ADR/0002-search-encoder.md).

### Why the image model is fp16 and not int8

The int8 version ranked all six pictures of a first small test correctly, but the public set
showed that it finds far fewer pictures. Recall@1 / Recall@5 among the same 500 images, with
the first 250 queries of each language:

| Image model | Text model | English | Japanese |
|---|---|---|---|
| int8 (95 MB) | int8 | 0.416 / 0.696 | 0.192 / 0.452 |
| q4 (63 MB) | int8 | 0.728 / 0.932 | 0.312 / 0.576 |
| **fp16 (186 MB)** | **int8** | **0.744 / 0.952** | **0.320 / 0.592** |
| fp16 | fp16 (565 MB) | 0.776 / 0.944 | 0.408 / 0.700 |

The fp16 text model would improve Japanese, but needs about 380 MB more memory. The q4 image
model is nearly as good as fp16 and would save about 310 MB.

## Object detection

### Method

- **Public set:** the same 500 images of COCO val2017 as above, with the boxes of COCO.
- **mAP** is the official COCO measure in percent, calculated with pycocotools and with the
  settings that the authors of YOLOX used. They report 40.5 for `yolox_s` and 32.8 for `yolox_tiny`
  on all 5,000 images, so the numbers here are plausible for a sample.
- **Precision and recall in the app** use the default settings of the app. Precision is the
  share of detections that are right, and recall is the share of objects that were found. A
  detection is right if it overlaps the object by at least half (IoU 0.5).
- **Own set:** photos of desks in bright, dim and backlit light. **Not measured yet.** It needs
  photos by the project owner, described in [own_objects.toml](evaluation/own_objects.toml).

```shell
uv run python scripts/eval_detection.py --data DATA_FOLDER --own evaluation-photos
```

Leave out `--own` to measure only the public set.

<!-- begin detection -->
| Detector | mAP | mAP at IoU 0.5 | Small | Medium | Large | Precision in the app | Recall in the app |
|---|---|---|---|---|---|---|---|
| `yolox_s` | 41.1 | 58.7 | 25.8 | 49.0 | 58.9 | 75% | 56% |
| `yolox_tiny` | 35.0 | 51.7 | 15.8 | 38.9 | 52.9 | 76% | 45% |

| Object | In the images | `yolox_s` precision / recall | `yolox_tiny` precision / recall |
|---|---|---|---|
| backpack | 26 | 56% / 38% | 40% / 15% |
| book | 110 | 67% / 22% | 50% / 4% |
| bottle | 55 | 59% / 36% | 60% / 22% |
| cell phone | 16 | 75% / 56% | 60% / 38% |
| chair | 189 | 49% / 39% | 63% / 22% |
| cup | 67 | 67% / 55% | 62% / 43% |
| keyboard | 16 | 50% / 56% | 77% / 62% |
| laptop | 18 | 76% / 72% | 86% / 67% |
| mouse | 11 | 89% / 73% | 100% / 73% |
| remote | 29 | 60% / 21% | 33% / 7% |
| scissors | 5 | 100% / 20% | 100% / 20% |
| tv | 33 | 77% / 70% | 69% / 61% |

Measured on 12th Gen Intel(R) Core(TM) i5-12500H (12 cores, 16 threads), 8 GB RAM, Windows 11.
<!-- end detection -->

### Known weak spots

- **Small objects.** The mAP of `yolox_s` is 26 for small objects and 59 for large ones. A cup at
  the other end of the room is often missed.
- **Books and remote controls** are missed about four times out of five. In COCO, many books are
  spines on a shelf, so a single book on a desk may work better.
- **Chairs** are wrong about as often as they are right.
- **`yolox_tiny`** is about three times as fast (see [BENCHMARKS.md](BENCHMARKS.md)), but it finds
  45% of the objects instead of 56%. That is why `yolox_s` is the default.
- **Notebooks and pens** cannot be detected, because COCO has no such classes. They can only be
  found by meaning.
- Scissors, mice, keyboards, phones and laptops appear fewer than 20 times in the images, so their
  numbers are rough.
- **"Not seen" does not mean "was not there".** One missed frame matters little, because the app
  looks several times a second. An object that is always small or half covered can stay
  unseen.
- **Dim and backlit rooms** have not been measured.

## Voice

### Method

[`scripts/eval_voice.py`](../scripts/eval_voice.py) plays recordings to the speech models and
checks whether the app would do the same as for the typed sentence. The exact words do not
matter: `きのう` instead of `昨日` is right, but another action, object or time is wrong.

There are seven sentences per language: four kinds of question, "Pause the camera", "Delete
everything" and one request that the app cannot answer. Each was spoken by three **synthetic
voices**, with one second of silence before and two after it. Noise means white noise, three
times per recording.

### Results

| Language | Model | No noise | Speech 20 dB louder than noise | Speech 10 dB louder |
|---|---|---|---|---|
| English | Whisper base.en, int8 | 21 of 21 | 62 of 63 | 57 of 63 |
| Japanese | ReazonSpeech k2 v2, int8 | 21 of 21 | 63 of 63 | 63 of 63 |

The details are in [voice.json](evaluation/voice.json).

### What this shows

- The whole chain works in both languages. It does not show how well people are understood.
  Synthetic voices are clear, have no accent and do not hesitate, so expect worse results.
- A mistake is usually harmless: "What do you see?" heard as "What do you say?" gets the answer
  that the app cannot do this. No request was mistaken for a pause or a deletion.
- With silence after the sentence, the Japanese model leaves out its end. The app removes that
  silence. The English model gets worse if it is removed, so there it stays.
- In silence, both models invent words, so the app does not ask them if nobody spoke.
