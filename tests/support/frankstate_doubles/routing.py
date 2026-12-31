"""Typed consumer contracts checked by mypy and executed in graph tests."""

import operator
from typing import Annotated, Any, Literal, TypedDict, assert_type

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from frankstate import WorkflowBuilder
from frankstate.entity.edge import ConditionalEdge, SequenceEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode
from frankstate.entity.statehandler import StateCommander, StateEnhancer


class Log(TypedDict):
    events: Annotated[list[str], operator.add]


class Context(TypedDict):
    enabled: bool


class Record(StateEnhancer):
    event: str

    def enhance(self, state: Log) -> dict[str, list[str]]:
        return {"events": [self.event]}


class Linear(GraphLayout):
    def build_runtime(self) -> dict[str, Any]:
        return {}

    def layout(self) -> None:
        steps = [SimpleNode(Record(event=name), name) for name in "abc"]
        self.pipeline = SequenceEdge(steps)
        self.entry = SimpleEdge(START, "a")
        self.exit = SimpleEdge("c", END)


class Explicit(Linear):
    def layout(self) -> None:
        self.steps = [SimpleNode(Record(event=name), name) for name in "abc"]

    def get_edges(self) -> list[SimpleEdge | ConditionalEdge]:
        return [
            SimpleEdge(START, "a"),
            SimpleEdge("a", "b"),
            SimpleEdge("b", "c"),
            SimpleEdge("c", END),
        ]


def first(state: Log, config: RunnableConfig) -> Literal["a"]:
    assert config.get("configurable", {}).get("active")
    return "a"


async def second(state: Log, runtime: Runtime[Context]) -> Literal["b"]:
    assert runtime.context["enabled"]
    return "b"


class Review(StateCommander):
    _destinations = {"approve": "a", "reject": "b"}

    async def command(self, state: Log, config: RunnableConfig) -> Command[str]:
        choice = config.get("configurable", {})["choice"]
        return Command(goto=self._destinations[choice], update={"events": ["review"]})


class Branches(GraphLayout):
    def build_runtime(self) -> dict[str, Any]:
        return {}

    def layout(self) -> None:
        self.a = SimpleNode(Record(event="a"), "a")
        self.b = SimpleNode(Record(event="b"), "b")
        self.first = ConditionalEdge(START, evaluator=first)
        self.second = ConditionalEdge(START, evaluator=second)


def build_branches() -> CompiledStateGraph[Log, Context, Log, Log]:
    builder = WorkflowBuilder(Branches, StateGraph(Log, context_schema=Context))
    assert_type(builder, WorkflowBuilder[Log, Context, Log, Log])
    assert_type(builder.workflow, StateGraph[Log, Context, Log, Log])
    return assert_type(builder.compile(), CompiledStateGraph[Log, Context, Log, Log])


class Request(TypedDict):
    text: str


class Reply(TypedDict):
    result: str


class Exchange(Request, Reply):
    pass


class Respond(StateEnhancer):
    def enhance(self, state: Request, runtime: Runtime[Context]) -> dict[str, str]:
        text = state["text"]
        return {"result": text.upper() if runtime.context["enabled"] else text}


class ExchangeLayout(GraphLayout):
    def build_runtime(self) -> dict[str, Any]:
        return {}

    def layout(self) -> None:
        self.respond = SimpleNode(Respond(), "respond")
        self.entry = SimpleEdge(START, "respond")
        self.exit = SimpleEdge("respond", END)


def build_exchange() -> CompiledStateGraph[Exchange, Context, Request, Reply]:
    default = WorkflowBuilder(ExchangeLayout, StateGraph(Exchange))
    assert_type(default, WorkflowBuilder[Exchange, None, Exchange, Exchange])
    assert_type(default.workflow, StateGraph[Exchange, None, Exchange, Exchange])
    assert_type(
        default.compile(), CompiledStateGraph[Exchange, None, Exchange, Exchange]
    )

    builder = WorkflowBuilder(
        layout=ExchangeLayout,
        workflow=StateGraph(
            state_schema=Exchange,
            context_schema=Context,
            input_schema=Request,
            output_schema=Reply,
        ),
    )
    assert_type(builder.workflow, StateGraph[Exchange, Context, Request, Reply])
    return assert_type(
        builder.compile(), CompiledStateGraph[Exchange, Context, Request, Reply]
    )
