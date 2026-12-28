# ADR 0004: YOLOX instead of Ultralytics YOLO

- Status: accepted
- Date: 2026-12-27

## Context

Version 0.1 used YOLOv8 by Ultralytics. It is under AGPL-3.0 unless one buys a licence, and
the AGPL would then apply to the whole app. This project is MIT.

## Decision

Objects are found with YOLOX by Megvii: `yolox_s` by default and `yolox_tiny` for slower computers. Both
are under Apache-2.0, and the authors publish ONNX files.

## Consequences

- The project can stay under the MIT licence.
- `yolox_s` finds 56% and `yolox_tiny` 45% of the objects in our test (see
  [EVALUATION.md](../EVALUATION.md)). Newer detectors are better. The port `Detector` allows
  another one, if its licence is permissive.
- The input is unusual: BGR, from 0 to 255, not normalised, with the picture in the top left corner. Tests
  protect this, because a mistake there lowers the quality without an error.
- COCO has no class for notebooks or pens.
