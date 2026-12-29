import sys
from typing import TYPE_CHECKING, Any

import pytest
from langgraph.graph import END, START, StateGraph

from frankstate import WorkflowBuilder
from frankstate.entity.edge import SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode
from frankstate.entity.statehandler import StateEnhancer
from tests.support.frankstate_doubles.stub import StaticMessageEnhancer

if TYPE_CHECKING:
    from collections import Counter as Hidden


class Dependencies(GraphLayout):
    if sys.version_info >= (3, 14):
        counts: Hidden[str]
    else:
        counts: "Hidden[str]"

    def build_runtime(self) -> dict[str, Any]:
        from collections import Counter

        return {"counts": Counter("abc")}

    def layout(self) -> None:
        pass


class Count(StateEnhancer):
    if sys.version_info >= (3, 14):
        counts: Hidden[str]
    else:
        counts: "Hidden[str]"

    def enhance(self, state: Any) -> dict[str, int]:
        return {"total": self.counts.total()}


def test_inherited_annotations_without_runtime_import() -> None:
    class Child(Dependencies):
        pass

    class Handler(Count):
        pass

    layout = Child()
    assert layout.get_nodes() == []
    assert Handler(counts=layout.counts).enhance({}) == {"total": 3}


@pytest.mark.parametrize("operation", ["replace", "append", "node"])
def test_hidden_declarations_fail_before_registration(operation: str) -> None:
    class Invalid(GraphLayout):
        routes: list[Any]

        def build_runtime(self) -> dict[str, Any]:
            return {"routes": [SimpleEdge(START, "a")]}

        def layout(self) -> None:
            self.node = SimpleNode(name="a", enhancer=StaticMessageEnhancer("a"))
            if operation == "replace":
                self.routes = [SimpleEdge("a", END)]
            elif operation == "append":
                self.routes.append(SimpleEdge("a", END))
            else:
                self.routes.append(self.node)

    workflow = StateGraph(dict)
    with pytest.raises(ValueError, match="runtime dependency 'routes'"):
        WorkflowBuilder(Invalid, workflow)
    assert not workflow.nodes
    assert not workflow.edges
