import inspect

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from frankstate import WorkflowBuilder
from frankstate.entity.edge import ConditionalEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from tests.support.frankstate_doubles.layouts import LinearSyncLayout
from tests.support.frankstate_doubles.stub import FieldRouteEvaluator, FrankTestState

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("edge", "error"),
    [
        (SimpleEdge("linear_sync_node", END, bogus=True), "add_edge.*bogus"),
        (
            ConditionalEdge("linear_sync_node", FieldRouteEvaluator(), bogus=True),
            "add_conditional_edges.*bogus",
        ),
        (
            ConditionalEdge("linear_sync_node", FieldRouteEvaluator(), path=None),
            "add_conditional_edges.*multiple values.*path",
        ),
    ],
)
def test_langgraph_rejects_invalid_edge_options_during_assembly(edge, error):
    class InvalidEdge(LinearSyncLayout):
        def layout(self):
            super().layout()
            self.END_EDGE = edge

    with pytest.raises(TypeError, match=error):
        WorkflowBuilder(InvalidEdge, StateGraph(FrankTestState))


def test_new_native_edge_options_reach_the_graph(monkeypatch):
    seen = []
    add_edge = StateGraph.add_edge
    add_conditional_edges = StateGraph.add_conditional_edges

    def extended_edge(self, start_key, end_key, label=None):
        seen.append(label)
        return add_edge(self, start_key, end_key)

    def extended_branch(self, source, path, path_map=None, *, audit=False):
        seen.append(audit)
        return add_conditional_edges(self, source, path, path_map)

    monkeypatch.setattr(StateGraph, "add_edge", extended_edge)
    monkeypatch.setattr(StateGraph, "add_conditional_edges", extended_branch)

    class Extended(LinearSyncLayout):
        def layout(self):
            super().layout()
            self.START_EDGE = SimpleEdge(START, "linear_sync_node", label="entry")
            self.END_EDGE = ConditionalEdge(
                "linear_sync_node", FieldRouteEvaluator(), {"done": END}, audit=True
            )

    builder = WorkflowBuilder(Extended, StateGraph(FrankTestState))
    assert seen == ["entry", True]
    result = builder.compile().invoke({"messages": [], "route": "done"})
    assert result["messages"][-1].content == "linear-sync-response"


def test_constructor_registers_a_complete_layout_once():
    class Counted(LinearSyncLayout):
        calls = 0

        def build_runtime(self):
            Counted.calls += 1
            return super().build_runtime()

    builder = WorkflowBuilder(Counted, StateGraph(FrankTestState))
    assert Counted.calls == 1
    assert list(builder.workflow.nodes) == ["linear_sync_node"]
    assert builder.layout.get_nodes() == [builder.layout.LINEAR_NODE]
    assert len(builder.workflow.edges) == 2
    assert builder.compile.__self__ is builder.workflow
    with pytest.raises(AttributeError):
        builder.workflow = StateGraph(FrankTestState)
    policy = RetryPolicy(max_attempts=2)
    builder.workflow.set_node_defaults(retry_policy=policy)
    with pytest.raises(TypeError, match="bogus"):
        builder.compile(bogus=True)
    assert builder.compile().nodes["linear_sync_node"].retry_policy == (policy,)
    builder.compile()
    assert Counted.calls == 1


def test_registration_failure_requires_a_fresh_graph():
    class Repairable(LinearSyncLayout):
        broken = True

        def layout(self):
            super().layout()
            if self.broken:
                self.END_EDGE = SimpleEdge(["linear_sync_node", "missing"], END)

    graph = StateGraph(FrankTestState)
    with pytest.raises(ValueError, match="missing"):
        WorkflowBuilder(Repairable, graph)
    assert "linear_sync_node" in graph.nodes
    Repairable.broken = False
    builder = WorkflowBuilder(Repairable, StateGraph(FrankTestState))
    assert (
        builder.compile().invoke({"messages": []})["messages"][-1].content
        == "linear-sync-response"
    )


def test_compile_failure_keeps_graph_available_for_topology_repair():
    class Incomplete(LinearSyncLayout):
        def layout(self):
            super().layout()
            self.END_EDGE = SimpleEdge("linear_sync_node", "missing")

    builder = WorkflowBuilder(Incomplete, StateGraph(FrankTestState))
    graph = builder.workflow
    with pytest.raises(ValueError, match="missing"):
        builder.compile()
    graph.add_node("missing", lambda state: {}).add_edge("missing", END)
    assert "missing" in builder.compile().get_graph().nodes


def test_layout_reads_only_its_inherited_runtime_keys():
    class Unrelated:
        extra: str

    class Parent(GraphLayout):
        model: "UnknownModel"  # noqa: F821 - the layout only needs the name

    class Index(GraphLayout):
        index: int

    class Combined(Unrelated, Parent, Index):
        index: int

        def build_runtime(self):
            return {"model": object(), "index": 1}

        def layout(self):
            self.routes = {"a": SimpleEdge("a", END)}

    layout = Combined()
    assert not layout.get_edges()
    assert layout.index == 1
    assert layout.model is layout.runtime["model"]

    class Missing(Combined):
        def build_runtime(self):
            return {"index": 1}

    with pytest.raises(ValueError, match="model"):
        Missing().get_nodes()


def test_mermaid_preserves_interrupts_without_recompiling_or_mutating_metadata(
    monkeypatch,
):
    builder = WorkflowBuilder(LinearSyncLayout, StateGraph(FrankTestState))
    compiled = builder.compile(interrupt_before=["linear_sync_node"])
    monkeypatch.setattr(
        builder.workflow, "compile", lambda: pytest.fail("unexpected compile")
    )
    clean = builder.to_mermaid(compiled, xray=True)
    full = builder.to_mermaid(compiled, with_metadata=True)
    assert "__interrupt" in clean and "__interrupt" in full
    assert "linear-sync" not in clean and "linear-sync" in full
    assert builder.to_mermaid(compiled) == clean
    assert compiled.get_graph().nodes["linear_sync_node"].metadata["tags"] == [
        "linear-sync"
    ]


def test_native_streaming_v2():
    graph = WorkflowBuilder(LinearSyncLayout, StateGraph(FrankTestState)).compile()
    parts = list(graph.stream({"messages": []}, version="v2", stream_mode="updates"))
    assert [part["type"] for part in parts] == ["updates"]
    assert (
        parts[0]["data"]["linear_sync_node"]["messages"][0].content
        == "linear-sync-response"
    )


@pytest.mark.skipif(
    "trace_policy" not in inspect.signature(StateGraph.add_node).parameters,
    reason="LangGraph lacks trace_policy",
)
def test_node_trace_policy():
    from langgraph.types import TracePolicy

    policy = TracePolicy(process_inputs=lambda value: {"count": len(value)})

    class Traced(LinearSyncLayout):
        def layout(self):
            super().layout()
            self.LINEAR_NODE.kwargs["trace_policy"] = policy

    builder = WorkflowBuilder(Traced, StateGraph(FrankTestState))
    assert builder.workflow.nodes["linear_sync_node"].trace_policy is policy


@pytest.mark.skipif(
    "transformers" not in inspect.signature(StateGraph.compile).parameters,
    reason="LangGraph lacks transformers",
)
def test_native_compile_transformers():
    from langgraph.stream import UpdatesTransformer

    compiled = WorkflowBuilder(LinearSyncLayout, StateGraph(FrankTestState)).compile(
        transformers=[UpdatesTransformer]
    )
    assert UpdatesTransformer in compiled.stream_transformers
