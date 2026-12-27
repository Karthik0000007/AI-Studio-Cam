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
