"""Opens ONNX models. The app uses several at the same time."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import onnxruntime as ort


def open_session(path: Path, providers: Sequence[str]) -> Any:
    ort.disable_telemetry_events()  # see also ai_studio_cam/__init__.py
    options = ort.SessionOptions()
    # By default, the threads of a model wait for its next run in a busy loop. That slows down
    # the other models: detection took five times as long while a memory was being encoded.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=list(providers))
