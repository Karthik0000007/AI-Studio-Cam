# ADR 0001: Rebuild scope

- Status: accepted
- Date: 2026-12-26
- Decided by: Sairam Karthik Malladi (project owner)

## Context

Version 0.1 does not start from its declared dependencies, its package cannot be
built, and its CI cannot pass. Version 2.0 replaces that code instead of
repairing it.

## Decisions

1. **Private checks.** The owner has completed the private checks required before
   the rebuild. No details are recorded here.
2. **Earlier contributor.** Hemanth Damineni has been informed about the rebuild.
   The original copyright line in `LICENSE` stays, the owner's line is added below
   it, and Hemanth Damineni remains credited in the project.
3. **Licence.** The project stays MIT. Object detection will use YOLOX
   (Apache-2.0) instead of Ultralytics YOLO, which is AGPL-3.0 unless a commercial
   licence is bought.
4. **History.** Git history is not rewritten, and no branch is deleted or
   force-pushed. The 0.1 code stays reachable in the history from commit
   `5d1d19e`.
5. **Branch.** The rebuild is developed on the existing `Japan-ready` branch.
6. **ONNX Runtime variants.** `onnxruntime` and `onnxruntime-gpu` must never be
   installed together. The CPU package is in the `cpu` dependency group, which uv
   installs by default, and the GPU package is in the `gpu` extra. The two are
   declared as conflicting, so uv refuses to install both.
7. **PyTorch.** PyTorch is not a runtime dependency. If a later model comparison
   needs it to export a model, it goes in a development-only dependency group.

## Consequences

- Features of 0.1 are unavailable until the rebuild reintroduces them.
- The supported installation is from a clone with `uv sync`. Installing only the
  built wheel does not install ONNX Runtime, because dependency groups are not
  part of wheel metadata.
- The old model weights remain in the Git history, although they are no longer in
  the working tree.
