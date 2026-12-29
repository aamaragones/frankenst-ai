import asyncio
from dataclasses import dataclass
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import CachePolicy, RetryPolicy, TimeoutPolicy

import frankstate
from frankstate import WorkflowBuilder
from frankstate.entity.edge import SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode
from frankstate.entity.statehandler import StateEnhancer
from tests.support.frankstate_doubles.layouts import (
    CommandAsyncLayout,
    ConditionalAsyncEvaluatorLayout,
    ConditionalAsyncLayout,
    LinearAsyncLayout,
    LinearSyncLayout,
    ToolLoopLayout,
)
from tests.support.frankstate_doubles.stub import FrankTestState, StaticMessageEnhancer


@pytest.mark.unit
def test_frankstate_root_only_exposes_workflow_builder_shortcut() -> None:
    assert frankstate.__all__ == ["WorkflowBuilder"]
    assert frankstate.WorkflowBuilder is WorkflowBuilder
    assert not hasattr(frankstate, "GraphLayout")
    assert not hasattr(frankstate, "SimpleNode")
    assert not hasattr(frankstate, "SimpleEdge")
    assert not hasattr(frankstate, "StateEnhancer")
    assert not hasattr(frankstate, "NodeManager")


@pytest.mark.unit
def test_to_mermaid_returns_clean_offline_text_with_graph_nodes() -> None:
    builder = WorkflowBuilder(
        layout=LinearSyncLayout, workflow=StateGraph(state_schema=FrankTestState)
    )

    mermaid = builder.to_mermaid(builder.compile())

    assert isinstance(mermaid, str)
    assert mermaid.strip() != ""
    assert "linear_sync_node" in mermaid
    # tags are layout metadata and must not clutter the default diagram labels
    assert "linear-sync" not in mermaid


@pytest.mark.unit
def test_to_mermaid_with_metadata_keeps_node_tags() -> None:
    builder = WorkflowBuilder(
        layout=LinearSyncLayout, workflow=StateGraph(state_schema=FrankTestState)
    )

    mermaid = builder.to_mermaid(builder.compile(), with_metadata=True)

    assert "linear_sync_node" in mermaid
    assert "linear-sync" in mermaid


@pytest.mark.unit
def test_workflow_builder_rejects_invalid_layout() -> None:
    with pytest.raises(TypeError, match="`layout` to be a GraphLayout subclass"):
        WorkflowBuilder(layout=object, workflow=StateGraph(state_schema=FrankTestState))  # type: ignore[arg-type]


@pytest.mark.unit
def test_workflow_builder_compiles_linear_layout_once_and_runs_async_enhancer() -> None:
    builder = WorkflowBuilder(
        layout=LinearAsyncLayout, workflow=StateGraph(state_schema=FrankTestState)
    )

    first_compiled = builder.compile()
    second_compiled = builder.compile()
    result = asyncio.run(
        first_compiled.ainvoke({"messages": [HumanMessage(content="hi")]})
    )

    assert first_compiled is not None
    assert second_compiled is not None
    assert cast(LinearAsyncLayout, builder.layout).runtime_calls == 1
    assert cast(LinearAsyncLayout, builder.layout).layout_calls == 1
    assert result["messages"][-1].content == "linear-response"
    assert first_compiled.get_graph().nodes["linear_node"].metadata == {
        "tags": ["linear"]
    }


@pytest.mark.unit
def test_workflow_builder_passes_node_kwargs_through_add_node() -> None:
    class NodeKwargsLayout(GraphLayout):
        def build_runtime(self) -> dict[str, object]:
            return {}

        def layout(self) -> None:
            self.KWARGS_NODE = SimpleNode(
                enhancer=StaticMessageEnhancer("kwargs-response"),
                name="kwargs_node",
                defer=True,
                metadata={"owner": "core", "tags": ["kwargs"]},
            )
            self.START_EDGE = SimpleEdge(start_key=START, end_key=self.KWARGS_NODE.name)
            self.END_EDGE = SimpleEdge(start_key=self.KWARGS_NODE.name, end_key=END)

    builder = WorkflowBuilder(
        layout=NodeKwargsLayout, workflow=StateGraph(state_schema=FrankTestState)
    )
    compiled = builder.compile()

    assert compiled.get_graph().nodes["kwargs_node"].metadata == {
        "owner": "core",
        "tags": ["kwargs"],
        "defer": True,
    }


@pytest.mark.unit
def test_workflow_builder_forwards_node_fault_tolerance_kwargs() -> None:
    """BaseNode.kwargs forwards LangGraph fault-tolerance options.

    Covers `retry_policy`, `cache_policy`, `timeout`, `error_handler` and `defer`
    so that the generic passthrough seam stays compatible with LangGraph's
    per-node fault-tolerance controls without any frankstate code change.
    """
    retry_policy = RetryPolicy(max_attempts=2)
    cache_policy: CachePolicy[Any] = CachePolicy(ttl=30)
    timeout = TimeoutPolicy(run_timeout=5)

    def error_handler(state: dict[str, object]) -> dict[str, object]:
        return state

    class FaultTolerantLayout(GraphLayout):
        def build_runtime(self) -> dict[str, object]:
            return {}

        def layout(self) -> None:
            self.FT_NODE = SimpleNode(
                enhancer=StaticMessageEnhancer("ft-response"),
                name="ft_node",
                retry_policy=retry_policy,
                cache_policy=cache_policy,
                timeout=timeout,
                error_handler=error_handler,
                defer=True,
                metadata={"tags": ["ft"]},
            )
            self.START_EDGE = SimpleEdge(start_key=START, end_key=self.FT_NODE.name)
            self.END_EDGE = SimpleEdge(start_key=self.FT_NODE.name, end_key=END)

    builder = WorkflowBuilder(
        layout=FaultTolerantLayout, workflow=StateGraph(state_schema=FrankTestState)
    )
    builder.compile()

    spec = builder.workflow.nodes["ft_node"]
    assert spec.retry_policy is retry_policy
    assert spec.cache_policy is cache_policy
    assert spec.timeout is not None
    assert spec.timeout.run_timeout == 5
    assert spec.defer is True
    assert spec.metadata == {"tags": ["ft"]}

    assert spec.error_handler_node == "__error_handler__ft_node"
    handler_spec = builder.workflow.nodes["__error_handler__ft_node"]
    assert handler_spec.is_error_handler is True


@pytest.mark.unit
def test_workflow_builder_compiles_linear_layout_and_runs_sync_enhancer() -> None:
    builder = WorkflowBuilder(
        layout=LinearSyncLayout, workflow=StateGraph(state_schema=FrankTestState)
    )

    compiled = builder.compile()
    result = compiled.invoke({"messages": [HumanMessage(content="hi")]})

    assert result["messages"][-1].content == "linear-sync-response"
    assert compiled.get_graph().nodes["linear_sync_node"].metadata == {
        "tags": ["linear-sync"]
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("route", "expected"),
    [("accept", "accepted"), ("reject", "rejected")],
)
def test_workflow_builder_routes_conditional_edges_through_langgraph(
    route: str, expected: str
) -> None:
    builder = WorkflowBuilder(
        layout=ConditionalAsyncLayout, workflow=StateGraph(state_schema=FrankTestState)
    )
    compiled = builder.compile()

    result = asyncio.run(
        compiled.ainvoke(
            {
                "messages": [HumanMessage(content="hi")],
                "route": route,
            }
        )
    )

    assert result["messages"][-1].content == expected
    assert set(compiled.get_graph().nodes) >= {
        "__start__",
        "router_node",
        "accept_node",
        "reject_node",
        "__end__",
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("route", "expected"),
    [("accept", "accepted"), ("reject", "rejected")],
)
def test_workflow_builder_routes_async_evaluators_through_langgraph(
    route: str, expected: str
) -> None:
    builder = WorkflowBuilder(
        layout=ConditionalAsyncEvaluatorLayout,
        workflow=StateGraph(state_schema=FrankTestState),
    )
    compiled = builder.compile()

    result = asyncio.run(
        compiled.ainvoke(
            {
                "messages": [HumanMessage(content="hi")],
                "route": route,
            }
        )
    )

    assert result["messages"][-1].content == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("decision", "expected_message"),
    [("accept", "accepted"), ("reject", "rejected")],
)
def test_workflow_builder_routes_command_nodes_and_applies_updates(
    decision: str, expected_message: str
) -> None:
    builder = WorkflowBuilder(
        layout=CommandAsyncLayout, workflow=StateGraph(state_schema=FrankTestState)
    )
    compiled = builder.compile()

    result = asyncio.run(
        compiled.ainvoke(
            {
                "messages": [HumanMessage(content="hi")],
                "decision": decision,
            }
        )
    )

    assert result["decision"] == decision
    assert result["messages"][-2].content == f"command:{decision}"
    assert result["messages"][-1].content == expected_message
    assert cast(CommandAsyncLayout, builder.layout).COMMAND_NODE.destinations == (
        "accept_node",
        "reject_node",
    )


@pytest.mark.unit
def test_workflow_builder_integrates_toolnode_with_frank_nodes() -> None:
    builder = WorkflowBuilder(
        layout=ToolLoopLayout, workflow=StateGraph(state_schema=FrankTestState)
    )
    compiled = builder.compile()

    result = asyncio.run(
        compiled.ainvoke(
            {
                "messages": [HumanMessage(content="use a tool")],
                "tool_text": "pikachu",
            }
        )
    )

    assert result["messages"][-1].content == "tool:PIKACHU"
    assert compiled.get_graph().nodes["summary_node"].metadata == {"tags": ["summary"]}


@dataclass
class GreetingContext:
    greeting: str


class RuntimeAwareLayout(GraphLayout):
    """An enhancer that asks LangGraph for `runtime`, as any node callable may."""

    def build_runtime(self) -> dict[str, object]:
        return {}

    def layout(self) -> None:
        class ContextEnhancer(StateEnhancer):
            def enhance(
                self, state: FrankTestState, runtime: Runtime[GreetingContext]
            ) -> Any:
                return {"messages": [AIMessage(content=runtime.context.greeting)]}

        self.CTX_NODE = SimpleNode(enhancer=ContextEnhancer(), name="ctx_node")
        self.START_EDGE = SimpleEdge(start_key=START, end_key=self.CTX_NODE.name)
        self.END_EDGE = SimpleEdge(start_key=self.CTX_NODE.name, end_key=END)


@pytest.mark.unit
def test_workflow_builder_preserves_context_schema_and_nodes_receive_the_runtime() -> (
    None
):
    builder = WorkflowBuilder(
        layout=RuntimeAwareLayout,
        workflow=StateGraph(
            state_schema=FrankTestState, context_schema=GreetingContext
        ),
    )

    assert builder.workflow.context_schema is GreetingContext
    result = builder.compile().invoke(
        {"messages": [HumanMessage(content="hi")]},
        context=GreetingContext(greeting="hello from runtime"),
    )

    assert result["messages"][-1].content == "hello from runtime"


@pytest.mark.unit
def test_workflow_builder_preserves_input_and_output_schemas() -> None:
    builder = WorkflowBuilder(
        layout=LinearSyncLayout,
        workflow=StateGraph(
            state_schema=FrankTestState,
            input_schema=FrankTestState,
            output_schema=FrankTestState,
        ),
    )

    assert builder.workflow.input_schema is FrankTestState
    assert builder.workflow.output_schema is FrankTestState


@pytest.mark.unit
def test_compile_forwards_checkpointer_and_interrupt_before_to_langgraph() -> None:
    builder = WorkflowBuilder(
        layout=LinearSyncLayout, workflow=StateGraph(state_schema=FrankTestState)
    )
    compiled = builder.compile(
        checkpointer=InMemorySaver(), interrupt_before=["linear_sync_node"]
    )
    config: RunnableConfig = {"configurable": {"thread_id": "pause"}}

    compiled.invoke({"messages": [HumanMessage(content="hi")]}, config)

    assert compiled.get_state(config).next == ("linear_sync_node",)
    assert compiled.invoke(None, config)["messages"][-1].content == (
        "linear-sync-response"
    )


@pytest.mark.unit
def test_compile_forwards_name_debug_store_and_cache() -> None:
    builder = WorkflowBuilder(
        layout=LinearSyncLayout, workflow=StateGraph(state_schema=FrankTestState)
    )
    store, cache = InMemoryStore(), InMemoryCache()

    compiled = builder.compile(name="named", debug=True, store=store, cache=cache)

    assert compiled.name == "named"
    assert compiled.debug is True
    assert compiled.store is store
    assert compiled.cache is cache


@pytest.mark.unit
def test_compile_is_the_native_bound_method() -> None:
    workflow = StateGraph(FrankTestState)
    builder = WorkflowBuilder(layout=LinearSyncLayout, workflow=workflow)
    assert builder.workflow is workflow
    assert builder.compile == workflow.compile
