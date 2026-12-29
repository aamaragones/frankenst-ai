import asyncio
import inspect
from typing import Any, ClassVar

import pytest

from frankstate.entity.statehandler import StateCommander, StateEnhancer, StateEvaluator
from tests.support.frankstate_doubles.builders import FakeRunnableBuilder
from tests.support.frankstate_doubles.stub import (
    AsyncFieldRouteEvaluator,
    FieldRouteEvaluator,
    FrankTestState,
    MissingDestinationsCommander,
    RoutingCommander,
    RunnableMessageEnhancer,
    StaticMessageEnhancer,
    SyncRunnableMessageEnhancer,
)


@pytest.mark.unit
def test_state_enhancer_injects_runnable_and_kwargs() -> None:
    builder = FakeRunnableBuilder(async_result={"content": "from-runnable"})
    enhancer = RunnableMessageEnhancer(runnable_builder=builder, marker="seen")

    result = asyncio.run(enhancer.enhance({"messages": []}))

    assert enhancer.runnable is not None
    assert enhancer.marker == "seen"
    assert builder.configure_calls == 1
    assert result["messages"][-1].content == "from-runnable"


@pytest.mark.unit
def test_state_enhancer_supports_sync_handlers() -> None:
    builder = FakeRunnableBuilder(sync_result={"content": "from-sync-runnable"})
    enhancer = SyncRunnableMessageEnhancer(runnable_builder=builder, marker="seen")

    result = enhancer.enhance({"messages": []})

    assert enhancer.runnable is not None
    assert enhancer.marker == "seen"
    assert builder.configure_calls == 1
    assert result["messages"][-1].content == "from-sync-runnable"


@pytest.mark.unit
def test_state_evaluator_injects_kwargs() -> None:
    evaluator = FieldRouteEvaluator(field="decision", marker="seen")

    assert evaluator.field == "decision"
    assert evaluator.marker == "seen"
    assert evaluator.evaluate({"decision": "accept"}) == "accept"


@pytest.mark.unit
def test_state_evaluator_supports_async_handlers() -> None:
    evaluator = AsyncFieldRouteEvaluator(field="decision", marker="seen")

    result = asyncio.run(evaluator.evaluate({"decision": "accept"}))

    assert evaluator.field == "decision"
    assert evaluator.marker == "seen"
    assert result == "accept"


@pytest.mark.unit
def test_statehandler_base_contracts_are_not_async_only() -> None:
    assert not inspect.iscoroutinefunction(StateEvaluator.evaluate)
    assert not inspect.iscoroutinefunction(StateEnhancer.enhance)


@pytest.mark.unit
def test_state_commander_returns_command_with_update() -> None:
    commander = RoutingCommander(
        destinations={"accept": "accept_node", "reject": "reject_node"}
    )

    command = commander.command({"decision": "reject"})

    assert command.goto == "reject_node"
    assert command.update is not None
    assert command.update["decision"] == "reject"
    assert command.update["messages"][-1].content == "command:reject"


@pytest.mark.unit
def test_state_commander_destinations_returns_backing_mapping() -> None:
    commander = RoutingCommander(destinations={"accept": "accept_node"})

    assert commander.destinations == {"accept": "accept_node"}


@pytest.mark.unit
def test_state_commander_route_maps_default_to_empty() -> None:
    commander = MissingDestinationsCommander()
    assert commander.destinations == commander.parent_destinations == {}


@pytest.mark.unit
def test_handler_kwargs_must_be_declared_by_a_class_annotation() -> None:
    with pytest.raises(
        TypeError, match=r"does not declare \['marker2'\].*Declared: \['marker'\]"
    ):
        RunnableMessageEnhancer(marker2="typo")

    with pytest.raises(
        TypeError, match=r"StaticMessageEnhancer does not declare \['bogus'\]"
    ):
        StaticMessageEnhancer("x", bogus=1)


@pytest.mark.unit
def test_handler_kwargs_declared_on_a_parent_class_are_accepted() -> None:
    class StrictFieldRouteEvaluator(FieldRouteEvaluator):
        pass

    evaluator = StrictFieldRouteEvaluator(field="decision", marker="inherited")

    assert evaluator.marker == "inherited"


@pytest.mark.unit
def test_handler_uses_annotation_names_only():
    class Configured(FieldRouteEvaluator):
        label: ClassVar[str] = "fixed"

    assert Configured(label="local").label == "local"


@pytest.mark.unit
@pytest.mark.parametrize("name", ["enhance", "evaluate", "runnable", "typo"])
def test_invalid_options_fail_before_building_the_runnable(name):
    builder = FakeRunnableBuilder(async_result={})
    with pytest.raises(TypeError, match=name):
        FieldRouteEvaluator(runnable_builder=builder, **{name: "unexpected"})
    assert builder.configure_calls == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "method", [StateCommander.command, StateEnhancer.enhance, StateEvaluator.evaluate]
)
def test_abstract_handlers_require_positional_state(method):
    signature = inspect.signature(method)
    with pytest.raises(TypeError, match="state"):
        signature.bind(object())
    signature.bind(object(), {}, config={})


@pytest.mark.unit
def test_open_ended_options_are_declared_as_a_dict() -> None:
    class ConfigurableEnhancer(StateEnhancer):
        options: dict[str, Any]

        def enhance(self, state: FrankTestState) -> dict[str, Any]:
            return dict(self.options)

    enhancer = ConfigurableEnhancer(options={"strict": True, "k": 3})

    assert enhancer.enhance({"messages": []}) == {"strict": True, "k": 3}
