from operator import add
from typing import Annotated, TypedDict

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Send

from frankstate import WorkflowBuilder
from frankstate.entity.edge import SequenceEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import CommandNode, NativeNode, SimpleNode, ToolGraphNode
from frankstate.entity.statehandler import StateCommander, StateEnhancer


@pytest.mark.unit
def test_parent_receives_parallel_sends_and_reduces_once():
    class Batch(TypedDict):
        items: list[int]
        results: Annotated[list[int], add]
        total: int

    class Delegate(StateCommander):
        _parent_destinations = {"map": "square"}

        def command(self, state: Batch) -> Command[str]:
            return Command(
                graph=Command.PARENT,
                goto=[Send(self.parent_destinations["map"], n) for n in state["items"]],
            )

    class Child(GraphLayout):
        def build_runtime(self):
            return {}

        def layout(self):
            self.dispatch = CommandNode(Delegate(), "dispatch")
            self.entry = SimpleEdge(START, "dispatch")

    child = WorkflowBuilder(Child, StateGraph(Batch)).compile()
    parent = StateGraph(Batch)
    parent.add_node("child", child, destinations=("square",))
    parent.add_node("square", lambda n: {"results": [n * n]})
    parent.add_node("sum", lambda state: {"total": sum(state["results"])})
    parent.add_edge(START, "child").add_edge("square", "sum").add_edge("sum", END)
    updates = list(parent.compile().stream({"items": [2, 3, 4]}, stream_mode="updates"))
    assert sorted(u["square"]["results"][0] for u in updates if "square" in u) == [
        4,
        9,
        16,
    ]
    assert [u["sum"] for u in updates if "sum" in u] == [{"total": 29}]


@pytest.mark.unit
def test_mixed_sequence_matches_native_tool_and_subgraph_execution():
    calls = []

    def double(value: int) -> int:
        """Double a number."""
        calls.append(value)
        return value * 2

    def request(state: MessagesState):
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "call", "name": "double", "args": {"value": 4}}],
                )
            ]
        }

    class Explain(StateEnhancer):
        def enhance(self, state: MessagesState):
            result = state["messages"][-1]
            assert isinstance(result, ToolMessage)
            return {"messages": [AIMessage(content=f"Result: {result.content}")]}

    def finish(state: MessagesState):
        return {"messages": [AIMessage(content=state["messages"][-1].content + "!")]}

    tools = ToolNode([double])
    handler = Explain()
    child = StateGraph(MessagesState).add_node("finish", finish)
    compiled = child.add_edge(START, "finish").compile()

    class Mixed(GraphLayout):
        def build_runtime(self):
            return {}

        def layout(self):
            self.start = SimpleEdge(START, "request")
            self.steps = SequenceEdge(
                [
                    NativeNode("request", request),
                    ToolGraphNode(tools),
                    SimpleNode(handler, "explain"),
                    NativeNode("child", compiled),
                ]
            )
            self.end = SimpleEdge("child", END)

    direct = StateGraph(MessagesState)
    direct.add_node("request", request)
    direct.add_node("tools", tools)
    direct.add_node("explain", handler.enhance)
    direct.add_node("child", compiled)
    direct.add_edge(START, "request").add_edge("request", "tools")
    direct.add_edge("tools", "explain").add_edge("explain", "child")
    direct.add_edge("child", END)

    for graph in (
        direct.compile(),
        WorkflowBuilder(Mixed, StateGraph(MessagesState)).compile(),
    ):
        calls.clear()
        assert dict(graph.get_subgraphs())["child"] is compiled
        messages = graph.invoke({"messages": []})["messages"]
        assert [m.content for m in messages] == ["", "8", "Result: 8", "Result: 8!"]
        assert calls == [4]
