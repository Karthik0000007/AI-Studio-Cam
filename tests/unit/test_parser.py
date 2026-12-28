from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from ai_studio_cam.domain.classes import COCO_CLASSES
from ai_studio_cam.search.parser import Intent, TimeRange, load_aliases, parse

TOKYO = ZoneInfo("Asia/Tokyo")
NOW = datetime(2027, 1, 15, 9, tzinfo=TOKYO)


def tokyo(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=TOKYO)


@pytest.mark.parametrize(
    ("text", "intent", "objects"),
    [
        ("When did I last see my phone?", Intent.LAST_SEEN, ("cell phone",)),
        ("Where is my phone?", Intent.LAST_SEEN, ("cell phone",)),
        ("私のスマホはどこですか。", Intent.LAST_SEEN, ("cell phone",)),
        ("ノートパソコンを最後に見たのはいつ？", Intent.LAST_SEEN, ("laptop",)),
        ("Find my laptop next to a bottle", Intent.FIND, ("laptop", "bottle")),
        ("What do you see?", Intent.CURRENT_VIEW, ()),
        ("今、何が見えますか。", Intent.CURRENT_VIEW, ()),
    ],
)
def test_planned_queries_without_a_time(
    text: str, intent: Intent, objects: tuple[str, ...]
) -> None:
    query = parse(text, NOW, TOKYO)

    assert (query.intent, query.objects, query.time_range) == (intent, objects, None)


@pytest.mark.parametrize("text", ["What did you see 30 minutes ago?", "３０分前に何を見ましたか"])
def test_planned_recap_queries(text: str) -> None:
    query = parse(text, NOW, TOKYO)

    assert query.intent is Intent.RECAP
    assert query.time_range == TimeRange(tokyo("2027-01-15T08:25"), tokyo("2027-01-15T08:35"))


def test_planned_word_without_a_class_is_kept_for_visual_search() -> None:
    query = parse("ノートを探してください。", NOW, TOKYO)

    assert (query.intent, query.objects, query.free_text) == (Intent.FIND, (), "ノート")


def test_planned_yesterday_query() -> None:
    query = parse("昨日の机", NOW, TOKYO)

    assert query.intent is Intent.FIND
    assert query.time_range == TimeRange(tokyo("2027-01-14T00:00"), tokyo("2027-01-15T00:00"))
    assert query.free_text == "机"


@pytest.mark.parametrize(
    ("text", "objects"),
    [
        ("find my notebook", ()),
        ("find my notebook pc", ("laptop",)),
        ("ＮＯＴＥＢＯＯＫ ＰＣ", ("laptop",)),
        ("ノートPCを探して", ("laptop",)),
        ("本を探して", ("book",)),
        ("日本の地図", ()),
        ("本日の写真", ()),
        ("一本のペン", ()),
        ("two cups and three books", ("cup", "book")),
        ("wine glass", ("wine glass",)),
        ("my glasses", ()),
        ("コーヒーカップ", ("cup",)),
        ("カップルの写真", ()),
        ("ワイヤレスマウス", ("mouse",)),
        ("マウスパッド", ()),
        ("keyboards", ("keyboard",)),
        ("the key", ()),
        ("cupboard", ()),
        ("私のphoneはどこ", ("cell phone",)),
        ("a cup, another cup", ("cup",)),
        ("orange cup", ("cup",)),
        ("my backpack", ("backpack",)),
    ],
)
def test_object_words(text: str, objects: tuple[str, ...]) -> None:
    assert parse(text, NOW, TOKYO).objects == objects


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("10 seconds ago", "2027-01-15T08:59:20", "2027-01-15T09:00:20"),
        ("five minutes ago", "2027-01-15T08:50", "2027-01-15T09:00"),
        ("an hour ago", "2027-01-15T07:30", "2027-01-15T08:30"),
        ("half an hour ago", "2027-01-15T08:25", "2027-01-15T08:35"),
        ("2時間前", "2027-01-15T06:30", "2027-01-15T07:30"),
        ("三十分前", "2027-01-15T08:25", "2027-01-15T08:35"),
        ("十五分前", "2027-01-15T08:40", "2027-01-15T08:50"),
        ("3 days ago", "2027-01-12T00:00", "2027-01-13T00:00"),
        ("３日前", "2027-01-12T00:00", "2027-01-13T00:00"),
        ("earlier", "2027-01-15T08:30", "2027-01-15T09:00"),
        ("さっきのカップ", "2027-01-15T08:30", "2027-01-15T09:00"),
        ("today", "2027-01-15T00:00", "2027-01-16T00:00"),
        ("今日のカップ", "2027-01-15T00:00", "2027-01-16T00:00"),
        ("yesterday", "2027-01-14T00:00", "2027-01-15T00:00"),
        ("the day before yesterday", "2027-01-13T00:00", "2027-01-14T00:00"),
        ("一昨日のカップ", "2027-01-13T00:00", "2027-01-14T00:00"),
    ],
)
def test_times(text: str, start: str, end: str) -> None:
    assert parse(text, NOW, TOKYO).time_range == TimeRange(tokyo(start), tokyo(end))


def test_day_follows_the_users_zone_and_its_clock_change() -> None:
    new_york = ZoneInfo("America/New_York")
    now = datetime(2027, 3, 15, 1, tzinfo=UTC)

    today = parse("today", now, new_york).time_range

    assert today is not None
    assert today.start.isoformat() == "2027-03-14T05:00:00+00:00"
    assert today.end - today.start == timedelta(hours=23)


@pytest.mark.parametrize(
    "text", ["99999999999 hours ago", "9999999 days ago", "12345 minutes ago", "0x5 minutes"]
)
def test_unreasonable_times_are_ignored(text: str) -> None:
    assert parse(text, NOW, TOKYO).time_range is None


@pytest.mark.parametrize(
    ("text", "free_text"),
    [
        ("Find the red cup", "red cup"),
        ("Please show me a cup of coffee yesterday", "a cup of coffee"),
        ("Find my laptop next to a bottle", "laptop next to a bottle"),
        ("Where are my keys?", "keys"),
        ("鍵はどこ？", "鍵"),
        ("赤いカップを見せて", "赤いカップ"),
        ("What do you see?", ""),
        ("   ", ""),
    ],
)
def test_free_text_is_what_the_picture_should_show(text: str, free_text: str) -> None:
    assert parse(text, NOW, TOKYO).free_text == free_text


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("What did you see yesterday?", Intent.RECAP),
        ("昨日何がありましたか", Intent.RECAP),
        ("What can you see right now?", Intent.CURRENT_VIEW),
        ("Where did I leave my keys?", Intent.LAST_SEEN),
        ("Did you see my phone yesterday?", Intent.FIND),
        ("red cup", Intent.FIND),
        ("", Intent.FIND),
    ],
)
def test_intents(text: str, intent: Intent) -> None:
    assert parse(text, NOW, TOKYO).intent is intent


def test_every_alias_belongs_to_a_class_the_detector_knows() -> None:
    aliases = load_aliases()

    assert {alias.class_name for alias in aliases if alias.class_name} <= set(COCO_CLASSES)
    texts = [alias.text for alias in aliases]
    assert len(texts) == len(set(texts))


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("なにがみえますか", Intent.CURRENT_VIEW),
        ("今何がみえますか", Intent.CURRENT_VIEW),
        ("いまなにが見える", Intent.CURRENT_VIEW),
        ("なにがうつっていますか", Intent.CURRENT_VIEW),
        ("きのうなにがありましたか", Intent.RECAP),
        ("さっきなにをみましたか", Intent.RECAP),
        ("さいごにみたのはいつ", Intent.LAST_SEEN),
    ],
)
def test_words_in_kana_mean_the_same(text: str, intent: Intent) -> None:
    """Speech recognition often writes in kana what people write in kanji."""
    assert parse(text, NOW, TOKYO).intent is intent
