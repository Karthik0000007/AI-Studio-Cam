"""Turns a question in English or Japanese into an intent, objects and a time range."""

import re
import tomllib
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from datetime import time as clock_time
from enum import StrEnum
from functools import cache
from importlib import resources

from ai_studio_cam.domain.classes import COCO_CLASSES


class Intent(StrEnum):
    CURRENT_VIEW = "current_view"
    LAST_SEEN = "last_seen"
    FIND = "find"
    RECAP = "recap"


@dataclass(frozen=True, slots=True)
class TimeRange:
    """From ``start`` up to, but not including, ``end``. Both are in UTC."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", self.start.astimezone(UTC))
        object.__setattr__(self, "end", self.end.astimezone(UTC))


@dataclass(frozen=True, slots=True)
class ParsedQuery:
    intent: Intent
    objects: tuple[str, ...]
    time_range: TimeRange | None
    free_text: str
    """What a matching picture shows, without times and phrases such as "find my"."""


@dataclass(frozen=True, slots=True)
class Alias:
    text: str
    class_name: str | None
    """None for a word that the detector has no class for."""
    pattern: re.Pattern[str]


def parse(text: str, now: datetime, tz: tzinfo) -> ParsedQuery:
    normal = _lower(text)
    time_range, rest = _take_time(normal, now, tz)
    return ParsedQuery(_intent(rest, time_range), _objects(rest), time_range, _free_text(rest))


def _lower(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return text.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")


def _strip(text: str) -> str:
    return " ".join(text.split()).strip(" ,.?!。、！？")


def normalise(text: str) -> str:
    """Return a sentence in lower case, without the punctuation around it."""
    return _strip(_lower(text))


def asks_to_find(sentence: str) -> bool:
    """Whether a normalised sentence is a request such as "show me", not only words."""
    return bool(_EN_REQUEST.search(sentence) or _JA_REQUEST.search(sentence))


# --- Objects ---------------------------------------------------------------------------

_KANJI = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々"
_KATAKANA = "\u30a1-\u30fa\u30fc-\u30ff"


def _pattern(alias: str) -> re.Pattern[str]:
    word = re.escape(alias)
    if alias.isascii():
        return re.compile(rf"(?<![a-z0-9]){word}(?:s|es)?(?![a-z0-9])")
    if re.fullmatch(f"[{_KANJI}]", alias):
        # One kanji is often part of another word: 日本 and 本日 contain 本.
        return re.compile(rf"(?<![{_KANJI}]){word}(?![{_KANJI}])")
    if re.fullmatch(f"[{_KATAKANA}]+", alias):
        # The last part of a compound says what it is: コーヒーカップ is a カップ, カップル is not.
        return re.compile(rf"{word}(?![{_KATAKANA}])")
    return re.compile(word)


@cache
def load_aliases() -> tuple[Alias, ...]:
    """Return every alias, longest first."""
    content = (resources.files("ai_studio_cam.search") / "aliases.toml").read_text("utf-8")
    config = tomllib.loads(content)
    words: dict[str, str | None] = {name: name for name in COCO_CLASSES if name != "orange"}
    for class_name, languages in config["classes"].items():
        words.update({word: class_name for group in languages.values() for word in group})
    words.update({word: None for group in config["visual"].values() for word in group})
    aliases = [Alias(word, class_name, _pattern(word)) for word, class_name in words.items()]
    return tuple(sorted(aliases, key=lambda alias: -len(alias.text)))


def _objects(text: str) -> tuple[str, ...]:
    found: dict[int, str] = {}
    for alias in load_aliases():
        for match in alias.pattern.finditer(text):
            if alias.class_name is not None:
                found[match.start()] = alias.class_name
        # Blank out what was matched, so that a shorter alias cannot match inside it.
        text = alias.pattern.sub(lambda match: "\0" * len(match.group()), text)
    return tuple(dict.fromkeys(found[position] for position in sorted(found)))


# --- Time ------------------------------------------------------------------------------

_EN_NUMBERS = {
    word: number
    for number, words in enumerate(
        ("a an one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), 1
    )
    for word in words.split()
}
_JA_DIGITS = {digit: number for number, digit in enumerate("一二三四五六七八九", 1)}
_NUMBER = rf"(?<![0-9a-z])(\d{{1,4}}|{'|'.join(_EN_NUMBERS)})"
_JA_NUMBER = r"(?<!\d)(\d{1,4}|(?<![一二三四五六七八九十])[一二三四五六七八九十]{1,3})"

_SECONDS = timedelta(seconds=1), timedelta(seconds=30)
_MINUTES = timedelta(minutes=1), timedelta(minutes=5)
_HOURS = timedelta(hours=1), timedelta(minutes=30)
_RECENTLY = timedelta(minutes=30)


def _number(text: str) -> int:
    if text.isdecimal():
        return int(text)
    if text in _EN_NUMBERS:
        return _EN_NUMBERS[text]
    tens, ten, ones = text.rpartition("十")
    return (_JA_DIGITS.get(tens, 1) * 10 if ten else 0) + _JA_DIGITS.get(ones, 0)


type _Reading = Callable[[re.Match[str], datetime, tzinfo], TimeRange]


def _ago(unit: tuple[timedelta, timedelta]) -> _Reading:
    size, margin = unit

    def read(match: re.Match[str], now: datetime, tz: tzinfo) -> TimeRange:
        centre = now.astimezone(UTC) - _number(match.group(1)) * size
        return TimeRange(centre - margin, centre + margin)

    return read


def _day(days: int | None) -> _Reading:
    """A calendar day in the user's zone, which is not always 24 hours long."""

    def read(match: re.Match[str], now: datetime, tz: tzinfo) -> TimeRange:
        ago = _number(match.group(1)) if days is None else days
        day = now.astimezone(tz).date() - timedelta(days=ago)
        return TimeRange(_midnight(day, tz), _midnight(day + timedelta(days=1), tz))

    return read


def _midnight(day: date, tz: tzinfo) -> datetime:
    return datetime.combine(day, clock_time(), tz)


def _half_hour_ago(match: re.Match[str], now: datetime, tz: tzinfo) -> TimeRange:
    centre = now.astimezone(UTC) - timedelta(minutes=30)
    return TimeRange(centre - _MINUTES[1], centre + _MINUTES[1])


def _recently(match: re.Match[str], now: datetime, tz: tzinfo) -> TimeRange:
    return TimeRange(now - _RECENTLY, now)


# The first match wins, so longer expressions come before those they contain.
_TIMES: tuple[tuple[re.Pattern[str], _Reading], ...] = tuple(
    (re.compile(pattern), reading)
    for pattern, reading in (
        (r"\bhalf an hour ago\b", _half_hour_ago),
        (_NUMBER + r" ?(?:seconds?|secs?) ago\b", _ago(_SECONDS)),
        (_NUMBER + r" ?(?:minutes?|mins?) ago\b", _ago(_MINUTES)),
        (_NUMBER + r" ?(?:hours?|hrs?) ago\b", _ago(_HOURS)),
        (_NUMBER + r" ?days? ago\b", _day(None)),
        (_JA_NUMBER + "秒前", _ago(_SECONDS)),
        (_JA_NUMBER + "分前", _ago(_MINUTES)),
        (_JA_NUMBER + "時間前", _ago(_HOURS)),
        (_JA_NUMBER + "日前", _day(None)),
        (r"\b(?:the )?day before yesterday\b|一昨日|おととい", _day(2)),
        (r"\byesterday\b|昨日|きのう", _day(1)),
        (r"\btoday\b|今日|本日", _day(0)),
        (r"\bearlier\b|さっき|先ほど|さきほど", _recently),
    )
)


def _take_time(text: str, now: datetime, tz: tzinfo) -> tuple[TimeRange | None, str]:
    """Return the time range and the text without it."""
    for pattern, reading in _TIMES:
        if match := pattern.search(text):
            try:
                time_range = reading(match, now, tz)
            except OverflowError:
                return None, text
            return time_range, f"{text[: match.start()]} {text[match.end() :]}"
    return None, text


# --- Intent and free text --------------------------------------------------------------

_LAST_SEEN = re.compile(
    r"\blast (?:see|saw|seen)\b"
    r"|\bwhere(?:'s| is| are| was| were| did)\b"
    r"|(?:最後|さいご)に[見み]|どこ|いつ[見み]"
)
_RECAP = re.compile(
    r"\bwhat (?:did (?:you|i|we) see|happened|was there)\b"
    r"|(?:何|なに)を[見み](?:まし)?た"
    r"|(?:何|なに)が(?:[見み]えまし|[見み]え|ありまし|あっ|[起お]きまし|[起お]き)た"
)
_CURRENT_VIEW = re.compile(
    r"\bwhat (?:do|can) you see\b|\bwhat(?:'s| is) (?:in view|there|visible)\b"
    r"|(?:何|なに)が(?:[見み]え|写って|映って|うつって)"
)

_EN_REQUEST = re.compile(
    r"^(?:please |can you |could you )*"
    r"(?:find|search for|look for|show me|show|when did (?:i|you|we) last see|when was"
    r"|where(?:'s| is| are| was| were)|where did (?:i|we) (?:leave|put)"
    r"|(?:did|have) (?:you|i|we) (?:see|seen)|do you see)\b"
)
_EN_OWNER = re.compile(r"^(?:(?:my|the|our|your|any)\b\s*)+")
_EN_END = re.compile(r"\b(?:please|last seen|right now|now)$")
_JA_OWNER = re.compile(r"^(?:今|の|私の|僕の|俺の|わたしの|、|\s)+")
_JA_REQUEST = re.compile(
    r"(?:を|は|が|って)?\s*(?:"
    r"(?:探し|さがし|見せ|検索し|表示し)て(?:ください|下さい|くれますか|くれ|ほしい)?"
    r"|どこ(?:です|にあります|にありました|にある|にいます)?か?"
    r"|最後に見たのは?(?:いつ(?:です)?か?)?"
    r"|いつ見(?:まし)?たか?"
    r")$"
)


def _intent(text: str, time_range: TimeRange | None) -> Intent:
    if _LAST_SEEN.search(text):
        return Intent.LAST_SEEN
    if _RECAP.search(text):
        return Intent.RECAP
    if _CURRENT_VIEW.search(text):
        return Intent.CURRENT_VIEW if time_range is None else Intent.RECAP
    return Intent.FIND


def _free_text(text: str) -> str:
    if _RECAP.search(text) or _CURRENT_VIEW.search(text):
        return ""
    text = _strip(text)
    text = _EN_REQUEST.sub("", text).strip()
    text = _EN_OWNER.sub("", text)
    text = _EN_END.sub("", text).strip()
    text = _JA_OWNER.sub("", text)
    return _strip(_JA_REQUEST.sub("", text))
