# Benchmarks

How fast the app is and how much memory it needs. The numbers between the marker comments are
written by `scripts/bench.py`. Do not edit them by hand.

**Still missing:** the run of 60 minutes with a real camera, and all runs on the graphics card.
Until then, nothing here says whether the memory use grows over time.

## Results

<!-- begin results -->
| Run | Detector | Runs on | Camera | Minutes | Results per second | Dropped frames | Inference p50 / p95 | Capture to display p50 / p95 | Search p50 / p95 | RAM start / end / peak |
|---|---|---|---|---|---|---|---|---|---|---|
| laptop-video-yolox_s-cpu | `yolox_s` | cpu | video | 1 | 12.0 | 1069 | 81 / 107 ms | 105 / 134 ms | 77 / 149 ms | 817 / 861 / 861 MB |
| laptop-video-yolox_tiny-cpu | `yolox_tiny` | cpu | video | 1 | 29.6 | 13 | 25 / 37 ms | 29 / 61 ms | 72 / 132 ms | 974 / 857 / 975 MB |

| Run | Target | Limit | Measured | Result |
|---|---|---|---|---|
| laptop-video-yolox_s-cpu | Inference p95 | < 250 ms | 107 ms | pass |
| laptop-video-yolox_s-cpu | Capture to display p95 | < 500 ms | 134 ms | pass |
| laptop-video-yolox_s-cpu | Search p95 | < 300 ms | 149 ms | pass |
| laptop-video-yolox_s-cpu | RAM | < 1536 MB | 861 MB | pass |
| laptop-video-yolox_s-cpu | RAM growth | < 5 % | 5.4 % | does not apply to this run |
| laptop-video-yolox_tiny-cpu | Inference p95 | < 250 ms | 37 ms | pass |
| laptop-video-yolox_tiny-cpu | Capture to display p95 | < 500 ms | 61 ms | pass |
| laptop-video-yolox_tiny-cpu | Search p95 | < 300 ms | 132 ms | pass |
| laptop-video-yolox_tiny-cpu | RAM | < 1536 MB | 975 MB | pass |
| laptop-video-yolox_tiny-cpu | RAM growth | < 5 % | -12.0 % | does not apply to this run |

| Run | Date | Computer | Power | Versions |
|---|---|---|---|---|
| laptop-video-yolox_s-cpu | 2026-12-27 | 12th Gen Intel(R) Core(TM) i5-12500H (12 cores, 16 threads), 8 GB RAM, Windows 11 | mains | python 3.12.16, onnxruntime 1.32.0, opencv 5.1.0, faiss 1.16.1 |
| laptop-video-yolox_tiny-cpu | 2026-12-27 | 12th Gen Intel(R) Core(TM) i5-12500H (12 cores, 16 threads), 8 GB RAM, Windows 11 | mains | python 3.12.16, onnxruntime 1.32.0, opencv 5.1.0, faiss 1.16.1 |
<!-- end results -->

## What was measured

The script starts the real app in its own process, over a temporary folder with 10,000 made-up
memories, and acts like a browser with the live view open. Saving is on, so faces are searched and
memories are encoded at the same time.

- **Camera "video":** a generated video with 1280 x 720 pixels and 30 pictures per second plays as
  the camera. It switches between two slightly moving photos every 6 seconds, which causes more
  saving than a normal desk would. It has no camera delay.
- **Dropped frames** are expected. The camera delivers more pictures than the detector can analyse,
  and the app always continues with the newest one instead of falling behind.
- **Capture to display** is the time from taking a picture until a program on the same computer
  has received all of it. The time a browser needs to draw it, usually one screen refresh, comes
  on top.
- **Search** is 100 questions in English and Japanese, asked one after another while the camera is
  on. The memories have random objects and vectors, so this says nothing about the quality.
- **RAM** is the memory in use (working set). Windows can take memory away from an app when other
  programs need it, so small changes in short runs mean nothing. The JSON files also contain the
  reserved address space, which is about 3.5 GB. Nearly 2.5 GB of that is set aside by libraries
  when they are loaded and is never used.

The targets were set in the plan before anything was measured.

## What the first run found

The first run missed three of the targets. These are the causes, and what changed:

| Measured | First run | Cause | Now |
|---|---|---|---|
| Inference p95 | 694 ms | Model threads waited in a busy loop and blocked the other models | 107 ms |
| Capture to display p95 | 759 ms | The same | 134 ms |
| Search p95 | 1365 ms | The same, and missing database indexes | 149 ms |

The first run was only 15 seconds long, so its numbers are rough.

## Run it yourself

Plug in the laptop, close other programs, and give each run its own name:

```shell
uv run aisc models fetch
uv run python scripts/bench.py laptop-camera-yolox_s-cpu-60min --source camera:0 --minutes 60
```

Your own memories are neither read nor changed. The results do not contain any pictures. The
pictures of the camera are saved in a temporary folder, which is deleted at the end.

### Graphics card

`onnxruntime-gpu` needs CUDA 13 and cuDNN 9. The second command installs NVIDIA's packages, which
have their own licence, only into your local environment. `--no-sync` keeps them there.

```shell
uv sync --no-group cpu --extra gpu
uv pip install "onnxruntime-gpu[cuda,cudnn]"
uv run --no-sync python scripts/bench.py laptop-camera-yolox_s-gpu --source camera:0 --provider cuda
uv run --no-sync python scripts/bench.py laptop-camera-yolox_tiny-gpu --source camera:0 --provider cuda --detector yolox_tiny
uv sync
```

The last command switches back to the processor version.
