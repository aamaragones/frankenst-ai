import asyncio
from collections.abc import Callable
from typing import cast

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from core_ai_examples.components.edges.evaluators.route_tool_condition import (
    RouteToolCondition,
)
from core_ai_examples.components.nodes.enhancers.simple_messages_ainvoke import (
    SimpleMessagesAsyncInvoke,
)
from core_ai_examples.components.runnables.oaklang_agent.oaklang_agent import (
    OakLangAgent,
)
from core_ai_examples.config.graph_layout import (
    simple_oak_config_graph as simple_oak_module,
)
from core_ai_examples.config.settings import get_settings
from core_ai_examples.schemas.stategraph.stategraph import SharedState
from core_ai_examples.services.llm.llm_services import LLMRuntime
from core_ai_examples.utils.config_loader import load_node_registry
from frankstate import WorkflowBuilder
from frankstate.entity.edge import ConditionalEdge, SimpleEdge
from frankstate.entity.node import SimpleNode, ToolGraphNode
from tests.support.core_ai_examples_doubles import ToolBindingFakeModel

pytestmark = pytest.mark.unit


def _registry() -> dict[str, dict[str, object]]:
    return load_node_registry(get_settings().config_nodes_file_path)


def _patch_simple_oak_runtime(
    published_runtime: Callable[..., LLMRuntime], response_content: str = "oak-response"
) -> BaseChatModel:
    fake_model = cast(
        BaseChatModel, ToolBindingFakeModel(response_content=response_content)
    )
    published_runtime(model=fake_model)
    return fake_model


def test_simple_oak_config_graph_build_runtime_resolves_all_runtime_dependencies(
    published_runtime: Callable[..., LLMRuntime],
) -> None:
    fake_model = _patch_simple_oak_runtime(published_runtime)
    layout = simple_oak_module.SimpleOakConfigGraph()

    runtime = layout.build_runtime()

    assert set(runtime) == {"CONFIG_NODES", "OAKLANG_AGENT"}
    assert runtime["CONFIG_NODES"]["OAKLANG_NODE"]["name"] == "OakLangAgent"
    assert runtime["CONFIG_NODES"]["OAKTOOLS_NODE"]["name"] == "OakTools"
    assert isinstance(runtime["OAKLANG_AGENT"], OakLangAgent)
    assert runtime["OAKLANG_AGENT"].model is fake_model
    declared = _registry()["SIMPLE_OAKTOOLS_NODE"]["metadata"]
    assert [tool.name for tool in runtime["OAKLANG_AGENT"].tools] == declared["tools"]  # type: ignore[index]


def test_simple_oak_config_graph_declares_nodes_edges_and_runnable_builders(
    published_runtime: Callable[..., LLMRuntime],
) -> None:
    _patch_simple_oak_runtime(published_runtime)
    layout = simple_oak_module.SimpleOakConfigGraph()

    nodes = layout.get_nodes()
    edges = layout.get_edges()
    runnable_builders = layout.get_runnable_builders()

    assert [node.name for node in nodes] == ["OakLangAgent", "OakTools"]
    assert isinstance(nodes[0], SimpleNode)
    assert isinstance(nodes[0].enhancer, SimpleMessagesAsyncInvoke)
    assert isinstance(nodes[1], ToolGraphNode)
    registry = _registry()
    assert nodes[0].kwargs == {"metadata": registry["OAKLANG_NODE"]["metadata"]}
    assert nodes[1].kwargs == {"metadata": registry["SIMPLE_OAKTOOLS_NODE"]["metadata"]}

    assert len(edges) == 3
    assert isinstance(edges[0], SimpleEdge)
    assert isinstance(edges[1], SimpleEdge)
    assert isinstance(edges[2], ConditionalEdge)
    assert edges[0].node_path == "OakLangAgent"
    assert edges[1].node_source == "OakTools"
    assert isinstance(edges[2].evaluator, RouteToolCondition)
    assert edges[2].map_dict == {"end": "__end__", "tools": "OakTools"}

    assert runnable_builders == [layout.OAKLANG_AGENT]


def test_simple_oak_config_graph_compiles_and_runs_with_workflow_builder(
    published_runtime: Callable[..., LLMRuntime],
) -> None:
    _patch_simple_oak_runtime(published_runtime, response_content="oak-layout-response")
    builder = WorkflowBuilder(
        config=simple_oak_module.SimpleOakConfigGraph,
        state_schema=SharedState,
    )

    compiled = builder.compile()
    result = asyncio.run(
        compiled.ainvoke({"messages": [HumanMessage(content="Hi Oak")]})
    )

    assert result["messages"][-1].content == "oak-layout-response"
    assert set(compiled.get_graph().nodes) >= {
        "__start__",
        "OakLangAgent",
        "OakTools",
        "__end__",
    }
    assert (
        compiled.get_graph().nodes["OakLangAgent"].metadata
        == _registry()["OAKLANG_NODE"]["metadata"]
    )
