import asyncio
from operator import add
from typing import Annotated, Literal, TypedDict

import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.types import Command, Send

from frankstate import WorkflowBuilder
from frankstate.entity.edge import SequenceEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import CommandNode, NativeNode, SimpleNode
from frankstate.entity.statehandler import StateCommander
from tests.support.frankstate_doubles.routing import Context, Log, Record

pytestmark = pytest.mark.unit


class Layout(GraphLayout):
    def build_runtime(self):
        return {}


class Count(TypedDict):
    count: int


class Jump(StateCommander):
    _parent_destinations = {"leave": "outer"}

    def command(self, state: Count) -> Command[Literal["outer"]]:
        return Command(graph=Command.PARENT, goto="outer", update={"count": 1})


def increment(state: Count) -> Count:
    return {"count": state["count"] + 1}


def test_parent_jump_and_subgraph_discovery_match_native_registration(monkeypatch):
    class Child(Layout):
        def layout(self):
            self.jump = CommandNode(Jump(), "jump")
            self.entry = SimpleEdge(START, "jump")

    child = WorkflowBuilder(Child, StateGraph(Count)).compile()

    class Parent(Layout):
        def layout(self):
            self.child = NativeNode("child", child, destinations={"outer": "leave"})
            self.outer = NativeNode("outer", increment)
            self.entry = SimpleEdge(START, "child")
            self.exit = SimpleEdge("outer", END)

    direct = StateGraph(Count)
    direct.add_node("child", child, destinations={"outer": "leave"})
    direct.add_node("outer", increment)
    direct.add_edge(START, "child")
    direct.add_edge("outer", END)
    native = direct.compile()
    workflow = StateGraph(Count)
    register = workflow.add_node
    seen = {}

    def capture(name, action, **kwargs):
        seen[name] = action
        return register(name, action, **kwargs)

    monkeypatch.setattr(workflow, "add_node", capture)
    graph = WorkflowBuilder(Parent, workflow).compile()
    assert seen["child"] is child
    assert seen["outer"] is increment
    assert dict(graph.get_subgraphs())["child"] is child
    assert "jump" in WorkflowBuilder.to_mermaid(graph, xray=True)
    assert "outer" not in WorkflowBuilder.to_mermaid(child)
    assert "leave" in WorkflowBuilder.to_mermaid(graph)
    assert graph.invoke({"count": 0}) == native.invoke({"count": 0}) == {"count": 2}


def test_mixed_command_routes_draw_only_local_targets_in_child() -> None:
    class Mixed(StateCommander):
        _destinations = {"stay": "local"}
        _parent_destinations = {"leave": "outer"}

        def command(self, state: Count) -> Command[Literal["local", "outer"]]:
            if state["count"]:
                return Command(graph=Command.PARENT, goto="outer")
            return Command(goto="local")

    class Child(Layout):
        def layout(self) -> None:
            self.route = CommandNode(Mixed(), "route", destinations={"local": "stay"})
            self.local = NativeNode("local", lambda state: {"count": 10})
            self.entry = SimpleEdge(START, "route")
            self.exit = SimpleEdge("local", END)

    child = WorkflowBuilder(Child, StateGraph(Count)).compile()
    diagram = WorkflowBuilder.to_mermaid(child)
    assert "stay" in diagram and "outer" not in diagram
    parent = StateGraph(Count)
    parent.add_node("child", child, destinations=("outer",))
    parent.add_node("outer", increment)
    parent.add_edge(START, "child")
    graph = parent.compile()
    assert graph.invoke({"count": 0}) == {"count": 10}
    assert graph.invoke({"count": 5}) == {"count": 6}


class Batch(TypedDict):
    items: list[int]
    results: Annotated[list[int], add]


def test_command_send_map_reduce() -> None:
    class Dispatch(StateCommander):
        _destinations = {"map": "square"}

        def command(self, state: Batch) -> Command[str]:
            return Command(goto=[Send("square", item) for item in state["items"]])

    class MapReduce(Layout):
        def layout(self) -> None:
            self.dispatch = CommandNode(Dispatch(), "dispatch")
            self.square = NativeNode("square", lambda item: {"results": [item * item]})
            self.entry = SimpleEdge(START, "dispatch")
            self.exit = SimpleEdge("square", END)

    graph = WorkflowBuilder(MapReduce, StateGraph(Batch)).compile()
    assert graph.invoke({"items": [2, 3, 5], "results": []})["results"] == [4, 9, 25]


def test_unknown_local_command_target_fails_at_compile() -> None:
    class Invalid(Jump):
        _destinations = {"stay": "missing"}

    class Child(Layout):
        def layout(self) -> None:
            self.jump = CommandNode(Invalid(), "jump")
            self.entry = SimpleEdge(START, "jump")

    with pytest.raises(ValueError, match="unknown node .*missing"):
        WorkflowBuilder(Child, StateGraph(Count)).compile()


def test_mixed_sequence_matches_direct_registration():
    async def search(state: Log, runtime: Runtime[Context]):
        assert runtime.context["enabled"]
        return {"events": ["search"]}

    chain = RunnableLambda(lambda state: {"events": ["chain"]})
    record = Record(event="record")

    class Mixed(Layout):
        def layout(self):
            self.pipeline = SequenceEdge(
                [
                    NativeNode("search", search),
                    SimpleNode(record, "record"),
                    NativeNode("chain", chain),
                ]
            )
            self.entry = SimpleEdge(START, "search")
            self.exit = SimpleEdge("chain", END)

    direct = StateGraph(Log, context_schema=Context)
    direct.add_sequence(
        [("search", search), ("record", record.enhance), ("chain", chain)]
    )
    direct.add_edge(START, "search")
    direct.add_edge("chain", END)
    graph = WorkflowBuilder(Mixed, StateGraph(Log, context_schema=Context)).compile()

    def run(compiled):
        return asyncio.run(compiled.ainvoke({"events": []}, context={"enabled": True}))

    assert (
        run(graph) == run(direct.compile()) == {"events": ["search", "record", "chain"]}
    )


def test_native_tool_node_preserves_identity():
    tools = ToolNode([])

    class Tools(Layout):
        def layout(self):
            self.tools = NativeNode("tools", tools)

    assert (
        WorkflowBuilder(Tools, StateGraph(Log)).workflow.nodes["tools"].runnable
        is tools
    )


def test_mutated_options_fail_before_any_registration():
    class Invalid(Layout):
        def layout(self):
            self.first = NativeNode("first", increment)
            self.second = NativeNode("second", increment)
            self.second.kwargs["retry_polciy"] = object()

    graph = StateGraph(Count)
    with pytest.raises(TypeError, match="retry_polciy"):
        WorkflowBuilder(Invalid, graph)
    assert not graph.nodes
