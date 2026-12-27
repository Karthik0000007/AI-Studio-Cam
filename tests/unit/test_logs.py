import io
import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from ai_studio_cam.logs import setup_logging

IMAGE = np.full((2, 2, 3), 123, np.uint8)
# Two pixel values in a row. A single number can also be part of a timestamp.
PIXELS = re.compile(r"123[\s,]+123")


@pytest.fixture
def console() -> Iterator[io.StringIO]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield io.StringIO()
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)


def read_records(folder: Path) -> list[dict[str, object]]:
    text = (folder / "aisc.log").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_file_is_json_and_console_is_readable(tmp_path: Path, console: io.StringIO) -> None:
    setup_logging(tmp_path / "logs", console)

    logging.getLogger("aisc.test").info("saved %s カップ", 3, extra={"event_id": "abc"})

    (record,) = read_records(tmp_path / "logs")
    assert record["message"] == "saved 3 カップ"
    assert record["level"] == "INFO"
    assert record["logger"] == "aisc.test"
    assert record["event_id"] == "abc"
    assert str(record["time"]).endswith("+00:00")
    assert "saved 3 カップ" in console.getvalue()
    assert "{" not in console.getvalue()


def test_logs_contain_no_image_or_query_text(tmp_path: Path, console: io.StringIO) -> None:
    assert PIXELS.search(str(IMAGE)) and PIXELS.search(repr(IMAGE))
    setup_logging(tmp_path, console)
    log = logging.getLogger("aisc.test")

    log.info("frame %s in %s", IMAGE, {"list": [IMAGE]})
    log.info("one %s", IMAGE)
    log.info(
        "search",
        extra={"query": "my secret", "text": "my secret", "transcript": "my secret", "raw": IMAGE},
    )

    for output in ((tmp_path / "aisc.log").read_text(encoding="utf-8"), console.getvalue()):
        assert not PIXELS.search(output)
        assert "my secret" not in output
        assert "<array 2x2x3>" in output


def test_exceptions_are_logged_as_one_json_line(tmp_path: Path, console: io.StringIO) -> None:
    setup_logging(tmp_path, console)

    try:
        raise RuntimeError("broken")
    except RuntimeError:
        logging.getLogger("aisc.test").exception("failed")

    (record,) = read_records(tmp_path)
    assert "RuntimeError: broken" in str(record["exception"])


def test_setting_up_twice_does_not_duplicate_records(tmp_path: Path, console: io.StringIO) -> None:
    setup_logging(tmp_path, console)
    setup_logging(tmp_path, console)

    logging.getLogger("aisc.test").info("once")

    assert len(read_records(tmp_path)) == 1


def test_console_that_cannot_print_japanese_does_not_fail(
    tmp_path: Path, console: io.StringIO
) -> None:
    ascii_console = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    setup_logging(tmp_path, ascii_console)

    logging.getLogger("aisc.test").info("カップ")
    ascii_console.flush()

    assert b"\\u30ab" in ascii_console.buffer.getvalue()  # type: ignore[attr-defined]
