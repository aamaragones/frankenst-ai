# 🧟 frankstate

[![release](https://github.com/aamaragones/frankenst-ai/actions/workflows/release.yaml/badge.svg?branch=main)](https://github.com/aamaragones/frankenst-ai/actions/workflows/release.yaml?query=branch%3Amain)
[![pypi](https://img.shields.io/pypi/v/frankstate.svg)](https://pypi.python.org/pypi/frankstate)
[![license](https://img.shields.io/github/license/aamaragones/frankenst-ai.svg)](https://github.com/aamaragones/frankenst-ai/blob/main/LICENSE)
[![downloads](https://static.pepy.tech/badge/frankstate/month)](https://pepy.tech/project/frankstate)
[![versions](https://img.shields.io/pypi/pyversions/frankstate.svg)](https://github.com/aamaragones/frankenst-ai)

`frankstate` is a lightweight pattern layer for assembling LangGraph workflows with clearer structure, stronger boundaries, and less duplicated graph wiring.

It does not replace LangGraph and it does not introduce a separate runtime. The compiled result is still a native LangGraph graph built with official LangGraph primitives.

## What The Package Provides

The published package focuses on reusable workflow assembly contracts:

- `WorkflowBuilder` to register a layout on a native `StateGraph`, and `to_mermaid(compiled)` to render a compilation.
- `GraphLayout` to separate runtime dependency construction from graph declaration.
- `SimpleNode`, `NativeNode`, `CommandNode`, `ToolGraphNode`, `SimpleEdge`, `SequenceEdge`, and `ConditionalEdge` to model graph structure.
  `ToolGraphNode` uses the explicit name, then the wrapped node's name, falling back to `tools` if neither is set.
- `StateEnhancer`, `StateEvaluator`, and `StateCommander` to keep node and routing logic aligned with LangGraph concepts.
- `RunnableBuilder` with `PromptMixin` and `RetrieverMixin` to assemble LCEL chains inside a layout.
- `NodeManager` and `EdgeManager` to normalize layout declarations into LangGraph registration calls.

## How a workflow is assembled

`WorkflowBuilder` asks the layout to build its dependencies and declare the workflow.
The managers turn those declarations into calls to `StateGraph`. Once compiled, the
graph runs directly in LangGraph.

```mermaid
flowchart TD
    W[Fresh StateGraph] --> A[WorkflowBuilder]
    A --> B[GraphLayout]
    B --> C[build_runtime]
    B --> D[layout]
    C --> E[RunnableBuilder]
    C --> F[Dependencies]
    D --> G[NodeManager]
    D --> H[EdgeManager]
    G --> I[SimpleNode]
    G --> J[CommandNode]
    G --> NN[NativeNode]
    G --> K[ToolGraphNode]
    H --> L[SimpleEdge]
    H --> M[ConditionalEdge]
    H --> Q[SequenceEdge]
    Q -->|adjacent pairs| L
    I --> N[Same StateGraph with layout registered]
    J --> N
    K --> N
    L --> N
    M --> N
    N -->|compile| O[CompiledStateGraph]
    O --> P[LangGraph Runtime]
```

### How state handlers map to LangGraph

A layout names each handler by its role. Nodes expose `action` and conditional
edges expose `path`. The managers prepare these methods for registration by
`WorkflowBuilder`. LangGraph calls them when the graph runs.

```mermaid
flowchart TD
    A[GraphLayout] --> B[SimpleNode]
    A --> C[CommandNode]
    A --> D[ConditionalEdge]
    B -->|enhancer| E[StateEnhancer]
    C -->|commander| F[StateCommander]
    D -->|evaluator| G[StateEvaluator]
    E --> H["enhance(state)"]
    F --> I["command(state)"]
    G --> J["evaluate(state)"]
    H --> K[NodeManager]
    I --> K
    J --> L[EdgeManager]
    K -->|action| M["StateGraph.add_node()"]
    L -->|path| N["StateGraph.add_conditional_edges()"]
    M --> O[LangGraph Runtime]
    N --> O
```

| Layout argument | frankstate responsibility | LangGraph contract |
|---|---|---|
| `SimpleNode(enhancer=...)` | `StateEnhancer.enhance()` produces a state update. | `add_node()` receives the method as `action`. |
| `CommandNode(commander=...)` | `StateCommander.command()` returns a `Command` with routing and optional updates. | `add_node()` receives the method as `action`; LangGraph applies `update` and `goto`. |
| `ConditionalEdge(evaluator=...)` | A function, `Runnable` or `StateEvaluator.evaluate()` returns a decision. | `add_conditional_edges()` receives the original path and optional `path_map`. |
| `NativeNode(name=..., action=...)` | Supply a callable, runnable or compiled subgraph. | `add_node()` receives the original action. |
| `ToolGraphNode(tool_node=...)` | The layout provides a `ToolNode`. | `add_node()` receives the original `ToolNode` as `action`. |
| `SimpleEdge(start_key=..., end_key=...)` | The layout connects nodes or declares a join. | `add_edge()` waits for every source in a list. |
| `SequenceEdge(nodes)` | The layout orders two or more distinct node declarations. | `add_edge()` connects each adjacent pair. |

For example, an evaluator can return `"review"` or `"end"`. The layout maps
those decisions to a review node and `END`, so the same evaluator can serve
workflows with different node names.

## Public API

The package root intentionally exports only:

```python
from frankstate import WorkflowBuilder
```

All other reusable contracts should be imported from subpackages, usually from
their concrete modules:

```python
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode, CommandNode, NativeNode, ToolGraphNode
from frankstate.entity.edge import SimpleEdge, ConditionalEdge, SequenceEdge
from frankstate.entity.statehandler import StateEnhancer, StateEvaluator, StateCommander
from frankstate.entity.runnable_builder import RunnableBuilder, PromptMixin, RetrieverMixin
from frankstate.managers.node_manager import NodeManager
from frankstate.managers.edge_manager import EdgeManager
```


## Installation

Requires Python 3.12.3 or later and LangGraph `>=1.3,<2`.

In your uv project:

```bash
uv add frankstate
```

The wheel contains only `frankstate`. To run the
[reference examples](https://github.com/aamaragones/frankenst-ai/blob/main/docs/examples.md),
clone the repository and run `make install-dev` or `make install-mcp`.

## Run a workflow offline

This layout has one state update and requires no credentials or model server.

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from frankstate import WorkflowBuilder
from frankstate.entity.edge import SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode
from frankstate.entity.statehandler import StateEnhancer


class State(TypedDict):
    text: str


class Normalize(StateEnhancer):
    def enhance(self, state: State) -> dict[str, str]:
        return {"text": state["text"].strip().lower()}


class TextLayout(GraphLayout):
    def build_runtime(self) -> dict[str, object]:
        return {}

    def layout(self) -> None:
        self.normalize = SimpleNode(name="normalize", enhancer=Normalize())
        self.entry = SimpleEdge(start_key=START, end_key=self.normalize.name)
        self.exit = SimpleEdge(start_key=self.normalize.name, end_key=END)


builder = WorkflowBuilder(layout=TextLayout, workflow=StateGraph(state_schema=State))
graph = builder.compile()
assert graph.invoke({"text": "  Hello  "}) == {"text": "hello"}
print(builder.to_mermaid(graph))
```

Pass a layout class and a fresh `StateGraph`. The builder creates `builder.layout`
and registers its nodes and edges on the supplied graph immediately. If registration
fails, retry with a new graph because some nodes or edges may already be registered.
The assembly managers are local to construction. `builder.workflow` always points
to the supplied graph. Use that graph to change the topology before compiling.

Declare nodes and edges as direct instance attributes or in a flat list or tuple
inside `layout()`. For example:

```python
self.edges = [SimpleEdge(START, "prepare"), SimpleEdge("prepare", "review")]
```

Declare each object once. Automatic discovery skips dictionaries, nested collections
and dependency fields. Reserve `build_runtime()` for dependencies. Every class
annotation declares a name, including `ClassVar`. Leave constants unannotated
to exclude them. Handler methods require a positional state argument.

Configure schemas directly on `StateGraph`. `builder.compile` is that graph's native
bound method, so it accepts LangGraph's compilation options and returns a
`CompiledStateGraph`. Apply graph defaults with `builder.workflow.set_node_defaults(...)`
before compiling. To include node metadata, call `builder.to_mermaid(graph, with_metadata=True)`.
Both views preserve interrupt markers.

Use `self.child = NativeNode(name="child", action=compiled_child)` inside
`layout()` to preserve subgraph discovery through `graph.get_subgraphs()`.
Native nodes can share a `SequenceEdge` with handler and tool nodes.
Recompiling a builder shares its handlers and clients. Keep per-run values
in graph state and request-specific data in `Runtime.context`. Create a fresh
builder when a dependency must be isolated.

## Connecting a sequence

Inside `layout()`, connect existing node declarations in order:

```python
from frankstate.entity.edge import SequenceEdge, SimpleEdge

steps = [self.retrieve, self.grade, self.generate]
self.entry = SimpleEdge(START, steps[0].name)
self.pipeline = SequenceEdge(steps)
self.exit = SimpleEdge(steps[-1].name, END)
```

`SequenceEdge` snapshots the order of two or more nodes with distinct names.
It accepts node declarations, while LangGraph's `add_sequence()` accepts actions
or named actions. You can declare nodes inline or share the same instance across
sequences. Each node keeps its metadata and retry policy. Keep `START` and `END`
outside the sequence. Use `SimpleEdge` for a cycle.

All adjacent connections are static. If `grade` also returns `Command(goto="rewrite")`
or a conditional edge selects `rewrite`, both `generate` and `rewrite` run.
For an exclusive choice, end the sequence at `grade` and route from there.

## Routing and joins

`ConditionalEdge(source, evaluator, path_map=None, **kwargs)` accepts positional or named
arguments. Pass a `StateEvaluator`, a synchronous or asynchronous function, or a
LangChain `Runnable`. For example, `RunnableLambda(route, name="decision")`
preserves the branch name. With LangGraph 1.3.6, supply both `route` and
`afunc=async_route` for a lambda with an asynchronous implementation.
Omit `path_map` when the evaluator returns node names directly.

Nodes, `SimpleEdge` and `ConditionalEdge` accept additional named options declared by the installed
`StateGraph.add_node()`, `add_edge()` or `add_conditional_edges()` method.
Node option names are checked at declaration and before registration. LangGraph checks
edge options during assembly. The layout supplies
handlers through `enhancer`, `commander` and `evaluator`. Only `NativeNode`
takes an explicit `action`; the edge manager supplies `path`.
All node declarations inherit from the abstract `BaseNode`. Its read-only
`action` property supplies the original callable or runnable to LangGraph.

`build_runtime()` must supply dependencies annotated by parent layouts too.
Keep declarations separate from dependency fields, including lists.
`CommandNode` requires at least one route. Map decisions to local nodes in
`StateCommander.destinations` and to nodes of the immediate parent in
`StateCommander.parent_destinations`. Supply either map or both.
Optional `CommandNode` labels use the reverse direction, from local node
names to display labels, and must cover the same targets. Keys and targets must
be non-blank strings. `CommandNode` captures the diagram targets at declaration.
`Command.goto` determines the actual route. Test approval and rejection by checking
the effects of each path, including any tool calls.

For example, a commander can set `_parent_destinations = {"finish": "writer"}`
and return `Command(graph=Command.PARENT, goto=self.parent_destinations["finish"])`.
In the parent layout use `NativeNode("research", child, destinations=("writer",))`
to draw the connection. For parallel work, pass a list of `Send` objects to
`goto` using the target names in the selected graph.

For a join, `SimpleEdge(start_key=["search", "rank"], end_key="summarize")`
waits for both nodes. For a single decision that starts several branches, return
a list of destinations from `evaluate()`. Independent routing methods from one
source need distinct function names; see the
[routing contracts](https://github.com/aamaragones/frankenst-ai/blob/main/docs/architecture.md#routing-and-visualization).

## LangGraph Alignment

`frankstate` keeps the official LangGraph execution model:

- `StateEnhancer` supports dictionary updates (including `TypedDict`), `Command`
  and `None`, synchronously or asynchronously. LangGraph can reject other
  mappings such as `UserDict` for structured state.
- `StateEvaluator` wraps the callable used by conditional edges.
- `StateCommander` wraps nodes that return official LangGraph `Command` objects.

The compiled graph still relies on LangGraph's own `StateGraph`, `add_node()`, `add_edge()`, `add_conditional_edges()`, and `Command`.

Handlers are configured from the layout line. `StateEnhancer` and `StateEvaluator` take a
`runnable_builder` plus keyword arguments that become attributes, and the subclass declares
each accepted keyword with a class annotation; an undeclared name raises `TypeError` where
the layout passed it, not at the first node run that reads a missing attribute.

Use an explicit constructor for mandatory dependencies. All three handler
types can declare minimum input keys. When the input contract is known, call
`RetrieveContext.validate_state_keys(available_keys)` in the layout. This checks
declared names; optional values can still be absent at run time.

```python
class RetrieveContext(StateEnhancer):
    required_state_keys = ("question",)

    def __init__(self, *, retriever: MyRetriever, strict: bool = False) -> None:
        super().__init__()
        self.retriever = retriever
        self.strict = strict

    async def enhance(self, state: SearchState):
        context = self.retriever.get_context(state["question"])
        if self.strict and not context:
            raise ValueError("No context found")
        return {"context": context}

RetrieveContext(retriever=my_retriever, strict=True)   # in the layout
```

## Repository Boundaries

If you are browsing the repository instead of the published package:

- `src/frankstate` is the reusable package.
- `src/core_ai_examples` contains the reference application, including its configuration,
  schemas, services and utilities.

Only `frankstate` is included in the published wheel.

## Runnable Builders

`RunnableBuilder` is a recommended way to organize LangChain LCEL builders inside a layout.
Optional capabilities can be added through cooperative multiple inheritance using mixins:

| Mixin | Adds |
|---|---|
| `PromptMixin` | Enforces a `_build_prompt(**kwargs)` hook |
| `RetrieverMixin` | Lazily initialized retriever from a `vectordb` or pre-built `retriever` |

`model` is optional. Reading `self.model` without a chat model raises `ValueError`.
Retrieval, embeddings and pure transformations can run independently of chat.

```
ChatBuilder   → PromptMixin, RunnableBuilder                   # prompt + model
RAGBuilder    → RetrieverMixin, PromptMixin, RunnableBuilder   # retriever + prompt + model
AgentBuilder  → PromptMixin, RunnableBuilder                   # prompt + tools (tools stored in subclass)
```

Working examples live in the repository under `src/core_ai_examples/components/runnables/`.
