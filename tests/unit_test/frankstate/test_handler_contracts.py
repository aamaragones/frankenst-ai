import asyncio
from typing import TypedDict, get_type_hints
from unittest.mock import Mock

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from frankstate import WorkflowBuilder
from frankstate.entity.edge import SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode
from frankstate.entity.statehandler import StateEnhancer
from tests.support.frankstate_doubles.handlers import (
    AsyncKeep,
    AsyncNormalize,
    AsyncReplace,
    AsyncUppercase,
    Keep,
    Normalize,
    Query,
    Replace,
    RetrieveContext,
    Text,
    Uppercase,
)
from tests.support.frankstate_doubles.stub import FieldRouteEvaluator, RoutingCommander

pytestmark = pytest.mark.unit


def single_node(schema, factory, **options):
    class Single(GraphLayout):
        def build_runtime(self):
            return {}

        def layout(self):
            self.step = SimpleNode(factory(), "step", **options)
            self.entry = SimpleEdge(START, "step")
            self.exit = SimpleEdge("step", END)

    return WorkflowBuilder(Single, StateGraph(schema))


@pytest.mark.parametrize(
    ("sync", "asynchronous", "expected"),
    [
        (Normalize, AsyncNormalize, "abc"),
        (Uppercase, AsyncUppercase, " ABC "),
        (Replace, AsyncReplace, "replacement"),
        (Keep, AsyncKeep, " abc "),
    ],
)
def test_updates_match_native_registration(sync, asynchronous, expected):
    for handler, use_async in [(sync, False), (asynchronous, True)]:
        native = StateGraph(Text)
        native.add_node("step", handler().enhance)
        native.add_edge(START, "step")
        native.add_edge("step", END)
        for graph in (native.compile(), single_node(Text, handler).compile()):
            data = {"text": " abc "}
            result = (
                asyncio.run(graph.ainvoke(data)) if use_async else graph.invoke(data)
            )
            assert result == {"text": expected}


@pytest.mark.parametrize("base", [Normalize, FieldRouteEvaluator, RoutingCommander])
def test_inherited_requirements_and_optional_keys(base):
    class RequiresQuery(base):
        required_state_keys = ("question", "context")

    class Inherited(RequiresQuery):
        pass

    Inherited.validate_state_keys(iter(get_type_hints(Query)))
    with pytest.raises(ValueError, match=r"Inherited.*\['context', 'question'\]"):
        Inherited.validate_state_keys(get_type_hints(Text))


@pytest.mark.parametrize("handler", [Normalize, FieldRouteEvaluator])
@pytest.mark.parametrize("option", ["required_state_keys", "validate_state_keys"])
def test_requirements_cannot_be_injected(handler, option):
    with pytest.raises(TypeError, match=option):
        handler(**{option: ()})


def test_same_handler_with_two_schemas_and_subgraph():
    class Extended(Text):
        tag: int

    handler = Normalize()
    for schema in (Text, Extended):
        handler.validate_state_keys(get_type_hints(schema))
        child = single_node(schema, lambda: handler).compile()
        parent = StateGraph(schema)
        parent.add_node("child", child)
        parent.add_edge(START, "child")
        data = {"text": " abc "}
        if schema is Extended:
            data["tag"] = 1
        assert parent.compile().invoke(data) == {**data, "text": "abc"}


def test_private_input_channel_outside_graph_schema():
    class Public(TypedDict):
        context: str

    class Private(GraphLayout):
        def build_runtime(self):
            return {}

        def layout(self):
            RetrieveContext.validate_state_keys(get_type_hints(Query))
            self.seed = SimpleNode(Seed(), "seed")
            self.lookup = SimpleNode(
                RetrieveContext(retriever=str.upper), "lookup", input_schema=Query
            )
            self.entry = SimpleEdge(START, "seed")
            self.next_step = SimpleEdge("seed", "lookup")

    class Seed(StateEnhancer):
        def enhance(self, state):
            return {"question": state["context"]}

    graph = WorkflowBuilder(Private, StateGraph(Public)).compile()
    assert graph.invoke({"context": "abc"}) == {"context": "ABC"}


def test_send_supplies_dynamic_input():
    class Public(TypedDict):
        context: str

    class Dispatch(GraphLayout):
        def build_runtime(self):
            return {}

        def layout(self):
            self.lookup = SimpleNode(
                RetrieveContext(retriever=str.upper), "lookup", input_schema=Public
            )

    workflow = StateGraph(Public)
    workflow.add_conditional_edges(
        START, lambda state: Send("lookup", {"question": state["context"]})
    )
    graph = WorkflowBuilder(Dispatch, workflow).compile()
    assert graph.invoke({"context": "abc"}) == {"context": "ABC"}


def test_root_without_requirements_skips_key_inspection():
    class NoUpdate(StateEnhancer):
        def enhance(self, state: str) -> None:
            assert state == "abc"

    NoUpdate.validate_state_keys(Mock())
    assert single_node(str, NoUpdate).compile().invoke("abc") == "abc"


def test_required_dependency_fails_at_assembly_and_default_is_optional():
    with pytest.raises(TypeError, match="retriever"):
        single_node(Query, RetrieveContext)
    handler = RetrieveContext(retriever=str.upper)
    assert handler.strict is False
    graph = single_node(Query, lambda: handler).compile()
    assert graph.invoke({"question": "abc"})["context"] == "ABC"


def test_recompile_shares_dependencies_and_new_builder_owns_its_resources():
    def create():
        retriever = Mock(side_effect=str.upper)
        return RetrieveContext(retriever=retriever)

    factory = Mock(side_effect=create)
    builder = single_node(Query, factory)
    first = builder.layout.step.enhancer
    for question in ("one", "two"):
        builder.compile().invoke({"question": question})
    factory.assert_called_once_with()
    assert first.retriever.call_count == 2
    other = single_node(Query, factory)
    other.compile().invoke({"question": "three"})
    other.layout.step.enhancer.retriever.assert_called_once_with("three")
    assert first.retriever.call_count == 2


def test_concurrent_requests_keep_independent_counters():
    class Counter(TypedDict):
        count: int

    async def run():
        barrier = asyncio.Barrier(2)

        class Increment(StateEnhancer):
            async def enhance(self, state: Counter) -> Counter:
                await asyncio.wait_for(barrier.wait(), timeout=5)
                return {"count": state["count"] + 1}

        graph = single_node(Counter, Increment).compile()
        return await asyncio.gather(*(graph.ainvoke({"count": n}) for n in (1, 10)))

    assert asyncio.run(run()) == [{"count": 2}, {"count": 11}]
