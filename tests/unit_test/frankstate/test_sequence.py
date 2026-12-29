import asyncio
from collections import Counter
from unittest.mock import patch

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import RetryPolicy, Send

from frankstate import WorkflowBuilder
from frankstate.entity.edge import ConditionalEdge, SequenceEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import BaseNode, CommandNode, SimpleNode, ToolGraphNode
from frankstate.entity.statehandler import StateEnhancer, StateEvaluator
from frankstate.managers.edge_manager import EdgeManager
from tests.support.frankstate_doubles.routing import (
    Explicit,
    Linear,
    Log,
    Record,
    Review,
)

pytestmark = pytest.mark.unit


def step(name, **kwargs):
    return SimpleNode(Record(event=name), name, **kwargs)


def test_snapshot_and_expansion_order():
    steps = [step(name) for name in "abc"]
    pipeline = SequenceEdge(steps)
    steps.reverse()
    manager = EdgeManager()
    manager.add_edges([SimpleEdge(START, "a"), pipeline, SimpleEdge("c", END)])
    assert [args for args, _ in manager.configs_edges()] == [
        (START, "a"),
        ("a", "b"),
        ("b", "c"),
        ("c", END),
    ]


@pytest.mark.parametrize(
    ("nodes", "error"),
    [
        ([], ValueError),
        ([step("a")], ValueError),
        ({step("a"), step("b")}, TypeError),
        (iter([step("a"), step("b")]), TypeError),
        ([step("a"), step("a")], ValueError),
        ([START, step("a")], TypeError),
        ("ab", TypeError),
    ],
)
def test_invalid_sequence(nodes, error):
    with pytest.raises(error, match="SequenceEdge"):
        SequenceEdge(nodes)


def test_overlapping_sequences_register_once():
    class Overlap(Linear):
        def layout(self):
            a, b, self.c = step("a"), step("b", metadata={"id": 2}), step("c")
            self.edges = [SequenceEdge((a, b)), SequenceEdge((b, self.c))]

    workflow = StateGraph(Log)
    with (
        patch.object(workflow, "add_node", wraps=workflow.add_node) as nodes,
        patch.object(workflow, "add_edge", wraps=workflow.add_edge) as edges,
    ):
        builder = WorkflowBuilder(Overlap, workflow)
        assert [c.args[0] for c in nodes.call_args_list] == ["c", "a", "b"]
        assert nodes.call_args_list[-1].kwargs["metadata"] == {"id": 2}
        assert [c.args for c in edges.call_args_list] == [("a", "b"), ("b", "c")]
    workflow.add_edge(START, "a").add_edge("c", END)
    assert builder.compile().invoke({"events": []})["events"] == list("abc")


def test_base_node_requires_action():
    class Incomplete(BaseNode):
        pass

    with pytest.raises(TypeError, match="action"):
        Incomplete("x")


def test_custom_node_action_in_layout_and_sequence():
    action = Record(event="a").enhance

    class Custom(BaseNode):
        @property
        def action(self):
            return action

    class CustomLayout(Linear):
        def layout(self):
            self.a = Custom("a")
            self.path = SequenceEdge([self.a, step("b")])
            self.entry = SimpleEdge(START, "a")
            self.exit = SimpleEdge("b", END)

    workflow = StateGraph(Log)
    with patch.object(workflow, "add_node", wraps=workflow.add_node) as register:
        builder = WorkflowBuilder(CustomLayout, workflow)
        assert register.call_args_list[0].args[1] is action
    assert builder.compile().invoke({"events": []})["events"] == ["a", "b"]


@pytest.mark.parametrize("case", ["direct", "collision"])
def test_invalid_registration_precedes_mutation(case):
    class Invalid(Linear):
        def layout(self):
            self.a = step("a")
            if case == "direct":
                self.other = self.a
            else:
                self.path = SequenceEdge([step("b"), step("a")])

    workflow = StateGraph(Log)
    with pytest.raises(ValueError):
        WorkflowBuilder(Invalid, workflow)
    assert not workflow.nodes


def test_linear_matches_native_and_explicit():
    native = StateGraph(Log)
    native.add_sequence([(name, Record(event=name).enhance) for name in "abc"])
    control = native.add_edge(START, "a").add_edge("c", END).compile()
    for layout in (Linear, Explicit):
        builder = WorkflowBuilder(layout, StateGraph(Log))
        for _ in range(2):
            graph = builder.compile()
            assert builder.to_mermaid(graph) == control.get_graph().draw_mermaid()
            assert graph.invoke({"events": []}) == control.invoke({"events": []})


def test_tool_action_preserved():
    tools = ToolNode([])

    class Tools(Linear):
        def layout(self):
            self.path = SequenceEdge([step("a"), ToolGraphNode(tools)])

    workflow = StateGraph(Log)
    with patch.object(workflow, "add_node", wraps=workflow.add_node) as register:
        WorkflowBuilder(Tools, workflow)
        assert register.call_args_list[-1].args[1] is tools


@pytest.mark.parametrize("middle", [True, False])
@pytest.mark.parametrize("choice", ["a", "b"])
def test_branch_keeps_static_successors(choice, middle):
    class Route(StateEvaluator):
        def evaluate(self, state: Log) -> str:
            return choice

    class Branch(Linear):
        def layout(self):
            self.entry = SimpleEdge(START, "x")
            self.pipeline = SequenceEdge([step("x"), step("y")])
            self.targets = [step("a"), step("b")]
            self.route = ConditionalEdge("x" if middle else "y", Route(), ["a", "b"])

    graph = WorkflowBuilder(Branch, StateGraph(Log)).compile()
    events = graph.invoke({"events": []})["events"]
    assert sorted(events) == sorted(["x", "y", choice])
    if not middle:
        assert events[-1] == choice


def test_async_command_keeps_static_successor():
    class Decision(Linear):
        def layout(self):
            self.entry = SimpleEdge(START, "x")
            self.pipeline = SequenceEdge(
                [step("x"), CommandNode(Review(), "review"), step("y")]
            )
            self.targets = [step("a"), step("b")]

    graph = WorkflowBuilder(Decision, StateGraph(Log)).compile()
    result = asyncio.run(
        graph.ainvoke({"events": []}, {"configurable": {"choice": "approve"}})
    )
    assert sorted(result["events"]) == sorted(["x", "review", "y", "a"])


@pytest.mark.parametrize("sequence", [True, False])
def test_local_retry_overrides_default(sequence):
    calls = Counter()

    class FailOnce(Record):
        def enhance(self, state: Log) -> dict[str, list[str]]:
            calls[self.event] += 1
            if calls[self.event] == 1:
                raise ValueError(self.event)
            return super().enhance(state)

    class Retry(Linear):
        def layout(self):
            self.a = SimpleNode(FailOnce(event="a"), "a")
            self.b = SimpleNode(
                FailOnce(event="b"),
                "b",
                retry_policy=RetryPolicy(max_attempts=1, retry_on=ValueError),
            )
            self.entry = SimpleEdge(START, "a")
            self.path = (
                SequenceEdge([self.a, self.b]) if sequence else SimpleEdge("a", "b")
            )
            self.exit = SimpleEdge("b", END)

    builder = WorkflowBuilder(Retry, StateGraph(Log))
    builder.workflow.set_node_defaults(
        retry_policy=RetryPolicy(
            max_attempts=2, retry_on=ValueError, initial_interval=0, jitter=False
        )
    )
    graph = builder.compile()
    assert "a --> b" in builder.to_mermaid(graph)
    with pytest.raises(ValueError) as error:
        graph.invoke({"events": []})
    assert error.value.args == ("b",)
    assert calls == {"a": 2, "b": 1}


@pytest.mark.parametrize("items", [[], ["x"], ["x", "y", "x"]])
def test_map_reduce_matches_explicit(items):
    class Dispatch(StateEvaluator):
        def evaluate(self, state: Log) -> list[Send] | list[str]:
            return [Send("worker", {"events": [item]}) for item in items] or ["reduce"]

    class Worker(StateEnhancer):
        def enhance(self, state: Log) -> dict[str, list[str]]:
            return {"events": state["events"]}

    class FanOut(GraphLayout):
        def build_runtime(self):
            return {}

        def layout(self):
            self.worker = SimpleNode(Worker(), "worker")
            self.route = ConditionalEdge(START, Dispatch(), ["worker", "reduce"])
            self.join = SimpleEdge("worker", "reduce")
            self.reduce = step("reduce")
            self.publish = step("publish")
            self.path = SimpleEdge("reduce", "publish")
            self.exit = SimpleEdge("publish", END)

    class Sequenced(FanOut):
        def layout(self):
            super().layout()
            self.path = SequenceEdge([self.reduce, self.publish])

    diagrams = []
    for layout in (FanOut, Sequenced):
        builder = WorkflowBuilder(layout, StateGraph(Log))
        graph = builder.compile()
        diagrams.append(builder.to_mermaid(graph))
        events = graph.invoke({"events": []})["events"]
        assert Counter(events[:-2]) == Counter(items)
        assert events[-2:] == ["reduce", "publish"]
    assert diagrams[0] == diagrams[1]
