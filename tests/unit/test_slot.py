import threading
import time

from ai_studio_cam.runtime.slot import LatestSlot


def test_only_the_newest_item_is_kept() -> None:
    slot: LatestSlot[int] = LatestSlot()
    for item in (1, 2, 3):
        slot.put(item)

    assert slot.get(0) == 3
    assert slot.dropped == 2
    assert slot.get(0) is None


def test_get_returns_none_after_the_timeout() -> None:
    slot: LatestSlot[int] = LatestSlot()
    start = time.monotonic()

    assert slot.get(0.05) is None
    assert time.monotonic() - start >= 0.04


def test_get_wakes_up_when_an_item_arrives() -> None:
    slot: LatestSlot[str] = LatestSlot()
    timer = threading.Timer(0.02, slot.put, ("item",))
    timer.start()

    assert slot.get(5) == "item"
    timer.join()


def test_cleared_item_is_not_delivered() -> None:
    slot: LatestSlot[int] = LatestSlot()
    slot.put(1)
    slot.clear()

    assert slot.get(0) is None


def test_ten_thousand_items_across_threads_do_not_deadlock() -> None:
    slot: LatestSlot[int] = LatestSlot()
    received: list[int] = []

    def consume() -> None:
        while not received or received[-1] != 9_999:
            item = slot.get(5)
            assert item is not None
            received.append(item)

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    for item in range(10_000):
        slot.put(item)
    consumer.join(10)

    assert not consumer.is_alive()
    assert received == sorted(set(received))
    assert len(received) + slot.dropped == 10_000
