import asyncio
from typing import Literal

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

from frankstate import WorkflowBuilder
from frankstate.entity.edge import ConditionalEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import CommandNode, SimpleNode
from frankstate.entity.statehandler import StateEvaluator
from tests.support.frankstate_doubles.routing import (
    Branches,
    Log,
    Record,
    Review,
    build_branches,
    build_exchange,
)

pytestmark = pytest.mark.unit


def test_distinct_input_context_and_output_schemas():
    graph = build_exchange()
    result = graph.invoke({"text": "hello"}, context={"enabled": True}, version="v2")
    assert result.value == {"result": "HELLO"}
    assert set(graph.get_input_jsonschema()["properties"]) == {"text"}
    assert set(graph.get_output_jsonschema()["properties"]) == {"result"}


def test_independent_paths_keep_literal_destinations_config_and_context():
    graph = build_branches()
    routes = {e.target for e in graph.get_graph().edges if e.source == START}
    assert routes == {"a", "b"}
    result = asyncio.run(
        graph.ainvoke(
            {"events": []},
            {"configurable": {"active": True}},
            context={"enabled": True},
        )
    )
    assert sorted(result["events"]) == ["a", "b"]


class Choose(StateEvaluator):
    def evaluate(self, state: Log) -> Literal["a", "b"]:
        return "a" if not state["events"] else "b"


def test_duplicate_branch_names_report_the_original_error_on_retry():
    class Duplicate(Branches):
        def layout(self):
            super().layout()
            self.first = ConditionalEdge(START, evaluator=Choose())
            self.second = ConditionalEdge(START, evaluator=Choose())

    with pytest.raises(ValueError, match="Branch with name `evaluate`"):
        WorkflowBuilder(Duplicate, StateGraph(Log))


@pytest.mark.parametrize("path_map", [None, ["a", "b"], {"a": "a", "b": "b"}])
def test_reuse_evaluator_name_on_different_sources(path_map):
    class Chain(Branches):
        def layout(self):
            super().layout()
            self.first = ConditionalEdge(START, evaluator=Choose(), path_map=path_map)
            self.second = ConditionalEdge("a", evaluator=Choose(), path_map=path_map)

    assert WorkflowBuilder(Chain, StateGraph(Log)).compile().invoke({"events": []})[
        "events"
    ] == [
        "a",
        "b",
    ]


def test_list_of_sources_waits_for_both_depths_before_join():
    seen = []

    class Join(Record):
        def enhance(self, state: Log) -> dict[str, list[str]]:
            seen.append(sorted(state["events"]))
            return super().enhance(state)

    class Both(StateEvaluator):
        def evaluate(self, state: Log) -> list[str]:
            return ["a", "b"]

    class Fork(GraphLayout):
        def build_runtime(self):
            return {}

        def layout(self):
            self.a = SimpleNode(Record(event="a"), "a")
            self.b = SimpleNode(Record(event="b"), "b")
            self.c = SimpleNode(Record(event="c"), "c")
            self.join = SimpleNode(Join(event="joined"), "join")
            self.start = ConditionalEdge(START, evaluator=Both(), path_map=["a", "b"])
            self.deep = SimpleEdge("b", "c")
            self.wait = SimpleEdge(start_key=["a", "c"], end_key="join")
            self.end = SimpleEdge("join", END)

    result = WorkflowBuilder(Fork, StateGraph(Log)).compile().invoke({"events": []})
    assert seen == [["a", "b", "c"]]
    assert result["events"][-1] == "joined"


def test_send_delivers_multiple_inputs_to_one_node():
    class Dispatch(StateEvaluator):
        def evaluate(self, state: Log) -> list[Send]:
            return [Send("worker", {"events": [item]}) for item in ["x", "y"]]

    class Worker(Record):
        def enhance(self, state: Log) -> dict[str, list[str]]:
            return {"events": state["events"]}

    class FanOut(GraphLayout):
        def build_runtime(self):
            return {}

        def layout(self):
            self.worker = SimpleNode(Worker(), "worker")
            self.route = ConditionalEdge(source=START, evaluator=Dispatch())

    assert sorted(
        WorkflowBuilder(FanOut, StateGraph(Log))
        .compile()
        .invoke({"events": []})["events"]
    ) == ["x", "y"]


@pytest.mark.parametrize("visual", [("b", "a"), {"a": "approve", "b": "reject"}])
def test_dynamic_command_diagram_matches_both_executions(visual):
    class Decisions(Branches):
        def layout(self):
            self.a = SimpleNode(Record(event="a"), "a")
            self.b = SimpleNode(Record(event="b"), "b")
            self.review = CommandNode(Review(), "review", destinations=visual)
            self.start = SimpleEdge(START, "review")

    builder = WorkflowBuilder(Decisions, StateGraph(Log))
    graph = builder.compile()
    drawing = builder.to_mermaid(graph)
    exits = [e for e in graph.get_graph().edges if e.source == "review"]
    assert {(e.target, e.conditional) for e in exits} == {("a", True), ("b", True)}
    for choice, target in Review().destinations.items():
        result = asyncio.run(
            graph.ainvoke({"events": []}, {"configurable": {"choice": choice}})
        )
        assert result["events"] == ["review", target]
        assert any(
            "review " in line and f"-> {target};" in line
            for line in drawing.splitlines()
        )
        if isinstance(visual, dict):
            assert choice in drawing


def test_literal_command_can_be_inferred_by_langgraph_but_dynamic_command_cannot():
    def fixed(state: Log) -> Command[Literal["a", "b"]]:
        return Command(goto="b")

    def dynamic(state: Log) -> Command[str]:
        return Command(goto="b")

    for fn, targets in [(fixed, {"a", "b"}), (dynamic, {END})]:
        graph = StateGraph(Log).add_node("review", fn).add_edge(START, "review")
        for key in ["a", "b"]:
            graph.add_node(key, Record(event=key).enhance).add_edge(key, END)
        compiled = graph.compile()
        assert compiled.invoke({"events": []})["events"] == ["b"]
        assert {
            e.target for e in compiled.get_graph().edges if e.source == "review"
        } == targets
