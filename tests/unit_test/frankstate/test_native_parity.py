import asyncio
from typing import TypedDict

import pytest
from langchain_core.runnables import RunnableConfig, RunnableLambda, RunnableSequence
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt

from frankstate import WorkflowBuilder
from frankstate.entity.edge import ConditionalEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import NativeNode, SimpleNode
from frankstate.managers.edge_manager import EdgeManager
from tests.support.frankstate_doubles.handlers import MappingUpdate

pytestmark = pytest.mark.unit


class Input(TypedDict):
    value: int


class Output(TypedDict):
    result: int


class State(Input, Output):
    pass


def build(declarative, node, router):
    graph = StateGraph(State, input_schema=Input, output_schema=Output)
    paths = {"run": node.name, "skip": END}
    if not declarative:
        graph.add_node(node.name, node.action, **node.kwargs)
        graph.add_conditional_edges(START, router, paths)
        graph.add_edge(node.name, END)
        return graph

    class Layout(GraphLayout):
        def build_runtime(self):
            return {}

        def layout(self):
            self.step = node
            self.route = ConditionalEdge(START, router, paths)
            self.exit = SimpleEdge(node.name, END)

    return WorkflowBuilder(Layout, graph)


def route(state):
    return "run" if state["value"] else "skip"


async def async_route(state):
    return route(state)


@pytest.mark.parametrize(
    "router",
    [
        RunnableLambda(route, name="decision"),
        RunnableLambda(route, afunc=async_route, name="decision"),
        RunnableSequence(RunnableLambda(dict), RunnableLambda(route), name="decision"),
    ],
)
def test_runnable_router(router):
    node = NativeNode("double", lambda state: {"result": state["value"] * 2})

    async def execute(declarative):
        graph = build(declarative, node, router).compile()
        return [await graph.ainvoke({"value": value}) for value in (2, 0)]

    expected = asyncio.run(execute(False))
    assert expected[0] == {"result": 4}
    assert asyncio.run(execute(True)) == expected
    manager = EdgeManager()
    manager.add_edges(ConditionalEdge(START, router))
    assert manager.configs_conditional_edges()[0][0][1] is router


@pytest.mark.parametrize("declarative", [False, True])
def test_mapping_validation(declarative):
    graph = build(declarative, SimpleNode(MappingUpdate(), "update"), route).compile()
    with pytest.raises(InvalidUpdateError, match="Expected dict"):
        graph.invoke({"value": 2})


def test_retry_and_sync_routing_parity():
    def execute(declarative):
        attempts = []

        def step(state):
            attempts.append(state["value"])
            if len(attempts) == 1:
                raise ValueError("retry")
            return {"result": state["value"]}

        policy = RetryPolicy(
            max_attempts=2, initial_interval=0, jitter=False, retry_on=ValueError
        )
        graph = build(
            declarative,
            NativeNode("step", step, retry_policy=policy),
            RunnableLambda(route, name="decision"),
        ).compile()
        return graph.invoke({"value": 5}), attempts

    assert execute(False) == execute(True) == ({"result": 5}, [5, 5])


def test_checkpoint_stream_and_subgraph_parity():
    def review(state: State, config: RunnableConfig):
        offset = interrupt(state["value"])
        return {"result": offset + config["configurable"]["increment"]}

    def execute(declarative):
        child = build(declarative, NativeNode("review", review), route).compile()
        graph = build(declarative, NativeNode("child", child), route).compile(
            checkpointer=InMemorySaver()
        )
        config = {"configurable": {"thread_id": "review", "increment": 3}}
        pause = graph.invoke({"value": 2}, config)
        assert pause["__interrupt__"][0].value == 2
        assert graph.get_state(config).next == ("child",)
        updates = list(graph.stream(Command(resume=4), config, stream_mode="updates"))
        assert updates == [{"child": {"result": 7}}]
        history = [(s.values, s.next) for s in graph.get_state_history(config)]
        assert history[0][0]["result"] == 7
        return (
            history,
            updates,
            [name for name, _ in graph.get_subgraphs()],
            graph.get_input_jsonschema(),
            graph.get_output_jsonschema(),
        )

    assert execute(False) == execute(True)
