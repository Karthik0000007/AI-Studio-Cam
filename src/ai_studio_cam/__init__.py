"""Local-first visual memory."""

import os
from importlib.metadata import version

# ONNX Runtime sends usage events to Microsoft by default. It reads this when it is loaded, so
# it must be set before any module of the app imports it.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

__version__ = version("ai-studio-cam")
