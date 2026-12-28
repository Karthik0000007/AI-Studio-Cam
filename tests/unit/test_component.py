from ai_studio_cam.domain.errors import ModelMissing
from ai_studio_cam.domain.types import ComponentState
from ai_studio_cam.runtime.component import Component, ComponentRegistry


class Recorder(Component):
    def __init__(self, name: str, log: list[str], error: Exception | None = None) -> None:
        super().__init__(name)
        self.log = log
        self.error = error

    def on_start(self) -> None:
        self.log.append(f"start {self.name}")
        assert self.status().state is ComponentState.STARTING
        if self.error:
            raise self.error

    def on_stop(self) -> None:
        self.log.append(f"stop {self.name}")


def test_a_failing_component_does_not_stop_the_others() -> None:
    log: list[str] = []
    registry = ComponentRegistry()
    for component in (
        Recorder("a", log),
        Recorder("b", log, ModelMissing("run fetch")),
        Recorder("c", log, RuntimeError("bug")),
        Recorder("d", log),
    ):
        registry.register(component)

    registry.start_all()

    assert [(s.name, s.state.value, s.code) for s in registry.statuses()] == [
        ("a", "ready", None),
        ("b", "failed", "model_missing"),
        ("c", "failed", "internal_error"),
        ("d", "ready", None),
    ]
    assert registry.statuses()[1].detail == "run fetch"


def test_components_stop_in_reverse_order() -> None:
    log: list[str] = []
    registry = ComponentRegistry()
    registry.register(Recorder("a", log))
    registry.register(Recorder("b", log))
    registry.start_all()
    log.clear()

    registry.stop_all()

    assert log == ["stop b", "stop a"]


def test_stop_can_be_called_twice_and_before_start() -> None:
    log: list[str] = []
    component = Recorder("a", log)

    component.stop()
    component.start()
    component.stop()
    component.stop()

    assert log == ["start a", "stop a"]
    assert component.status().state is ComponentState.DISABLED


def test_a_component_that_failed_to_start_is_still_cleaned_up() -> None:
    log: list[str] = []
    component = Recorder("a", log, RuntimeError("half open"))

    component.start()
    component.stop()

    assert log == ["start a", "stop a"]


def test_an_error_while_stopping_does_not_stop_the_others() -> None:
    class Stubborn(Recorder):
        def on_stop(self) -> None:
            raise RuntimeError("stuck")

    log: list[str] = []
    registry = ComponentRegistry()
    registry.register(Recorder("a", log))
    registry.register(Stubborn("b", log))
    registry.start_all()

    registry.stop_all()

    assert log[-1] == "stop a"
    assert all(s.state is ComponentState.DISABLED for s in registry.statuses())


def test_since_changes_only_when_the_status_changes() -> None:
    component = Recorder("a", [])
    component.set_status(ComponentState.DEGRADED, "storage_full", "disk")
    first = component.status()

    component.set_status(ComponentState.DEGRADED, "storage_full", "disk")

    assert component.status() == first
