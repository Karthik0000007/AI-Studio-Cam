"""Numbers about the running app in the Prometheus text format."""

from collections.abc import Sequence

from ai_studio_cam.domain.types import ComponentState
from ai_studio_cam.runtime.studio import Studio

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def metrics(studio: Studio) -> str:
    pipeline = studio.pipeline
    count, seconds = pipeline.inference_totals
    statuses = studio.statuses()
    lines = _metric(
        "component_ready",
        "gauge",
        "Whether a part of the app works.",
        [
            (f'{{component="{status.name}"}}', int(status.state is ComponentState.READY))
            for status in statuses
        ],
    )
    memory = next(status for status in statuses if status.name == "memory")
    if memory.state in (ComponentState.READY, ComponentState.DEGRADED):
        saved = studio.repository.count()
        lines += _metric("memories", "gauge", "Saved memories.", [("", saved)])
    lines += _metric(
        "inference_seconds",
        "summary",
        "Time to analyse a frame.",
        [("_sum", round(seconds, 6)), ("_count", count)],
    )
    for name, text, value in (
        ("dropped_frames", "Frames replaced before analysis.", pipeline.dropped_frames),
        ("detection_errors", "Frames that could not be analysed.", pipeline.detection_errors),
        ("dropped_events", "Changes not saved: too many waited.", studio.memory.dropped_events),
    ):
        lines += _metric(f"{name}_total", "counter", text, [("", value)])
    return "\n".join(lines) + "\n"


def _metric(name: str, kind: str, text: str, values: Sequence[tuple[str, float]]) -> list[str]:
    name = f"aisc_{name}"
    return [
        f"# HELP {name} {text}",
        f"# TYPE {name} {kind}",
        *(f"{name}{suffix} {value}" for suffix, value in values),
    ]
