from typing import TypedDict
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from frankstate import WorkflowBuilder
from frankstate.entity.edge import SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import CommandNode, SimpleNode
from frankstate.entity.statehandler import StateCommander, StateEnhancer

pytestmark = pytest.mark.unit


class ReviewState(TypedDict):
    status: str


class Prepare(StateEnhancer):
    def enhance(self, state: ReviewState) -> dict[str, str]:
        return {"status": "pending"}


class Review(StateCommander):
    _destinations = {"approve": "execute", "reject": END}

    def command(self, state: ReviewState) -> Command[str]:
        choice = interrupt("Approve?")
        return Command(goto=self.destinations[choice], update={"status": choice})


class Execute(StateEnhancer):
    effect: Mock

    def enhance(self, state: ReviewState) -> dict[str, str]:
        self.effect()
        return {"status": "executed"}


class Reviewed(GraphLayout):
    dependencies: list[SimpleEdge]

    def build_runtime(self) -> dict[str, object]:
        return {"dependencies": [SimpleEdge("prepare", "execute")]}

    def layout(self) -> None:
        self.effect = Mock()
        self.prepare = SimpleNode(Prepare(), "prepare")
        self.steps = (
            CommandNode(Review(), "review"),
            SimpleNode(Execute(effect=self.effect), "execute"),
        )
        self.start = SimpleEdge(START, "prepare")
        self.edges = [SimpleEdge("prepare", "review")]
        self.routes = {"unused": SimpleEdge("prepare", "execute")}


@pytest.mark.parametrize(
    ("choice", "expected", "calls"),
    [("reject", "reject", 0), ("approve", "executed", 1)],
)
def test_review_controls_effect(choice: str, expected: str, calls: int) -> None:
    builder = WorkflowBuilder(layout=Reviewed, workflow=StateGraph(ReviewState))
    assert isinstance(builder.layout, Reviewed)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": choice}}
    paused = graph.invoke({"status": "new"}, config)
    assert len(paused["__interrupt__"]) == 1
    assert graph.get_state(config).next == ("review",)
    builder.layout.effect.assert_not_called()
    result = graph.invoke(Command(resume=choice), config)
    assert result["status"] == expected
    assert graph.get_state(config).next == ()
    assert builder.layout.effect.call_count == calls


def test_discovery_preserves_order_and_excludes_dependencies() -> None:
    layout = Reviewed()
    assert [node.name for node in layout.get_nodes()] == [
        "prepare",
        "review",
        "execute",
    ]
    assert list(layout.get_edges()) == [layout.start, *layout.edges]


def test_langgraph_rejects_unknown_target() -> None:
    class Broken(Reviewed):
        def layout(self) -> None:
            super().layout()
            self.edges = [SimpleEdge("prepare", "missing")]

    builder = WorkflowBuilder(layout=Broken, workflow=StateGraph(ReviewState))
    with pytest.raises(ValueError, match="missing"):
        builder.compile()
