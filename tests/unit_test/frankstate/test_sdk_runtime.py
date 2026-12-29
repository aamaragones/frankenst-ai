import asyncio
from typing import TypedDict

import pytest
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import NodeError, NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.types import CachePolicy, Command, StateUpdate, TimeoutPolicy

from frankstate import WorkflowBuilder
from frankstate.entity.edge import SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode
from frankstate.entity.statehandler import StateEnhancer

pytestmark = pytest.mark.unit


class State(TypedDict):
    value: int


class Increment(StateEnhancer):
    def __init__(self):
        super().__init__()
        self.calls = []

    def enhance(self, state: State):
        self.calls.append(state["value"])
        return {"value": state["value"] + 1}


@pytest.fixture(params=["native", "declarative"])
def build(request):
    def assemble(action, **options):
        graph = StateGraph(State)
        if request.param == "native":
            graph.add_node("step", action.enhance, **options)
            graph.add_edge(START, "step")
            graph.add_edge("step", END)
            return graph

        class Layout(GraphLayout):
            def build_runtime(self):
                return {}

            def layout(self):
                self.STEP = SimpleNode(action, "step", **options)
                self.ENTRY = SimpleEdge(START, "step")
                self.EXIT = SimpleEdge("step", END)

        return WorkflowBuilder(Layout, graph)

    return assemble


def test_cache_reuses_only_matching_inputs_and_can_be_cleared(build):
    action = Increment()
    graph = build(action, cache_policy=CachePolicy()).compile(cache=InMemoryCache())
    for value in (1, 1, 2):
        assert graph.invoke({"value": value}) == {"value": value + 1}
    assert action.calls == [1, 2]
    graph.clear_cache()
    assert graph.invoke({"value": 1}) == {"value": 2}
    assert action.calls == [1, 2, 1]


def test_error_handler_recovers_with_original_node_error(build):
    seen = []

    class Fail(StateEnhancer):
        def enhance(self, state: State):
            raise ValueError("invalid input")

    def recover(state: State, error: NodeError):
        seen.append((error.node, type(error.error), str(error.error)))
        return Command(update={"value": -state["value"]})

    graph = build(Fail(), error_handler=recover).compile()
    assert graph.invoke({"value": 3}) == {"value": -3}
    assert seen == [("step", ValueError, "invalid input")]


def test_async_run_timeout_cancels_pending_action(build):
    cancelled = []

    class Wait(StateEnhancer):
        async def enhance(self, state: State):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(state["value"])
                raise

    graph = build(Wait(), timeout=TimeoutPolicy(run_timeout=0.1)).compile()

    async def run():
        with pytest.raises(NodeTimeoutError) as failure:
            await asyncio.wait_for(graph.ainvoke({"value": 4}), timeout=5)
        assert failure.value.kind == "run"
        assert cancelled == [4]

    asyncio.run(run())


def test_astream_events_reports_node_and_graph_outputs(build):
    action = Increment()
    graph = build(action).compile()

    async def collect():
        return [
            (event["name"], event["data"]["output"])
            async for event in graph.astream_events({"value": 2}, version="v2")
            if event["event"] == "on_chain_end"
            and (event["name"] == "step" or not event["parent_ids"])
        ]

    assert asyncio.run(collect()) == [
        ("step", {"value": 3}),
        ("LangGraph", {"value": 3}),
    ]
    assert action.calls == [2]


def test_bulk_updates_preserve_each_checkpoint_without_rerunning_node(build):
    action = Increment()
    graph = build(action).compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "bulk"}}
    assert graph.invoke({"value": 1}, config) == {"value": 2}
    original = graph.get_state(config)
    updated = graph.bulk_update_state(
        config,
        [[StateUpdate({"value": 5}, "step")], [StateUpdate({"value": 8}, "step")]],
    )
    assert graph.get_state(updated).values == {"value": 8}
    assert graph.get_state(original.config).values == {"value": 2}
    assert [s.values for s in graph.get_state_history(config, limit=3)] == [
        {"value": 8},
        {"value": 5},
        {"value": 2},
    ]
    assert action.calls == [1]
