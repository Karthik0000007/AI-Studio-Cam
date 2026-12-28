# ADR 0003: ONNX Runtime instead of PyTorch

- Status: accepted
- Date: 2026-12-27

## Context

The app must run on a laptop with 8 GB of memory and no graphics card. Version 0.1 used PyTorch. Its
environment took 6.6 GB of disk space and needed 1.4 GB of memory for the detector and CLIP.

## Decision

All vision models run on ONNX Runtime. PyTorch, Transformers and Ultralytics are not runtime
dependencies, and a test checks the whole dependency tree. PyTorch is only in the development group
`ly-clip`, for one conversion script.

## Consequences

- The environment of version 2.0 takes about 0.4 GB, with development tools. The app needs less than
  1 GB of memory (see [BENCHMARKS.md](../BENCHMARKS.md)).
- Pre- and postprocessing, such as decoding the output of YOLOX, is our own code and needs its own tests.
- Only models with an ONNX version can be used, or somebody has to convert them.
- By default, the threads of ONNX Runtime wait in a busy loop, and it sends usage events to Microsoft. The
  app turns off both.
- `onnxruntime` and `onnxruntime-gpu` overwrite each other's files, so uv refuses to install both.
