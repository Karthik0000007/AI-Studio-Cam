"""Logging: JSON lines in a rotating file, readable lines on the console.

Images and anything the user typed or said must never reach a log. The formatters
replace arrays and the fields named in ``PRIVATE_FIELDS``. Text placed directly in a
message cannot be recognised, so pass user text only through those fields, or not at all.
"""

import json
import logging
import logging.handlers
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np

PRIVATE_FIELDS = frozenset({"image", "query", "text", "transcript"})
_STANDARD_FIELDS = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


def _clean(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return f"<array {'x'.join(map(str, value.shape))}>"
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_clean(item) for item in value]
    return value


def _message(record: logging.LogRecord) -> str:
    message = str(_clean(record.msg))
    if isinstance(record.args, dict):
        return str(message % _clean(record.args))
    if record.args:
        return message % tuple(_clean(argument) for argument in record.args)
    return message


def _extra(record: logging.LogRecord) -> dict[str, Any]:
    return {
        key: "<private>" if key in PRIVATE_FIELDS else _clean(value)
        for key, value in vars(record).items()
        if key not in _STANDARD_FIELDS
    }


def _time(record: logging.LogRecord) -> datetime:
    return datetime.fromtimestamp(record.created, UTC)


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = _extra(record) | {
            "time": _time(record).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": _message(record),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


class _ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = f"{_time(record).astimezone():%H:%M:%S} {record.levelname:<7} {_message(record)}"
        if extra := _extra(record):
            line += " " + " ".join(f"{key}={value}" for key, value in extra.items())
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


class _ConsoleHandler(logging.StreamHandler[TextIO]):
    """Escapes characters that the terminal's encoding cannot show."""

    def format(self, record: logging.LogRecord) -> str:
        encoding = getattr(self.stream, "encoding", None) or "utf-8"
        return super().format(record).encode(encoding, "backslashreplace").decode(encoding)


def setup_logging(folder: Path, console: TextIO, level: int = logging.INFO) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    to_file = logging.handlers.RotatingFileHandler(
        folder / "aisc.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    to_file.setFormatter(_JsonFormatter())
    to_console = _ConsoleHandler(console)
    to_console.setFormatter(_ConsoleFormatter())

    root = logging.getLogger()
    for handler in root.handlers[:]:
        if isinstance(handler, _ConsoleHandler | logging.handlers.RotatingFileHandler):
            root.removeHandler(handler)
            handler.close()
    root.addHandler(to_file)
    root.addHandler(to_console)
    root.setLevel(level)
