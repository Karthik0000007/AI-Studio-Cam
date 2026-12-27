import io
from typing import Any

import bench
import pytest

GOOD: dict[str, Any] = {
    "provider": "cpu",
    "minutes": 60.0,
    "inference_ms": {"p50": 100, "p95": 249},
    "display_ms": {"p50": 100, "p95": 499},
    "search_ms": {"p50": 100, "p95": 299},
    "ram_mb": {"start": 1000, "end": 1049, "peak": 1100},
}


def test_percentiles_are_values_that_were_measured() -> None:
    assert bench.percentiles([float(value) for value in range(1, 101)]) == {"p50": 50, "p95": 95}
    assert bench.percentiles([7.0]) == {"p50": 7, "p95": 7}


def test_all_targets_can_pass() -> None:
    assert {target.passed for target in bench.targets(GOOD)} == {True}
    assert len(bench.targets(GOOD)) == 5


@pytest.mark.parametrize(
    ("change", "name"),
    [
        ({"inference_ms": {"p95": 250}}, "Inference p95"),
        ({"display_ms": {"p95": 500}}, "Capture to display p95"),
        ({"search_ms": {"p95": 300}}, "Search p95"),
        ({"ram_mb": {"start": 1400, "end": 1400, "peak": 1536}}, "RAM"),
        ({"ram_mb": {"start": 1000, "end": 1050, "peak": 1100}}, "RAM growth"),
    ],
)
def test_reaching_a_limit_is_a_fail(change: dict[str, Any], name: str) -> None:
    failed = [target.name for target in bench.targets(GOOD | change) if target.passed is False]

    assert failed == [name]


def test_what_was_not_measured_is_not_a_pass() -> None:
    """The growth target is for an hour, and the inference target is for the processor."""
    short = {target.name: target.passed for target in bench.targets(GOOD | {"minutes": 59.0})}
    gpu = {target.name: target.passed for target in bench.targets(GOOD | {"provider": "cuda"})}

    assert short["RAM growth"] is None
    assert gpu["Inference p95"] is None


def test_the_report_shows_the_limit_and_the_measured_value() -> None:
    lines = [f"{t.name} {t.limit} {t.value}" for t in bench.targets(GOOD)]

    assert lines[0] == "Inference p95 < 250 ms 249 ms"
    assert lines[4] == "RAM growth < 5 % 4.9 %"


def test_the_stream_reader_returns_when_a_picture_was_taken_and_had_arrived() -> None:
    part = b"Content-Type: image/jpeg\r\nContent-Length: 4\r\nX-Timestamp: 1000.250\r\n\r\nJPEG\r\n"
    stream = io.BytesIO(b"--frame\r\n" + part + b"--frame\r\n" + part + b"--frame\r\n")

    delays = list(bench.display_delays(stream, clock=lambda: 1000.5))

    assert delays == [250.0, 250.0]
