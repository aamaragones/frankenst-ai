---
type: Concept
title: Architecture
description: Repository layers and the dependency rule, the frankstate assembly lifecycle, entity contracts, native graph configuration and node options, and the invariants the tests enforce.
tags: [architecture, frankstate, langgraph, layers, contracts]
generated:
    by: OpenCode/gpt-6.3-astra
    at: "2026-12-28T20:38:41Z"
---

# Architecture

`frankstate` is not a runtime. It is a thin assembly layer that turns a declarative
`GraphLayout` into an official LangGraph `CompiledStateGraph`. Everything else in this
repository exists to show one way of consuming it. How to run the examples is in
[examples.md](examples.md); how models are configured in [llm-services.md](llm-services.md).

## Layers and the dependency rule

`src/` contains two Python packages. `frankstate` supplies the published SDK
([release policy](release.md)). `core_ai_examples` consumes it. All paths below
are relative to `src/core_ai_examples/`. Use `core_ai_examples.` for imports
across layers.

| Layer | Role | Dependency rule |
| --- | --- | --- |
| `components/` | Nodes, edges, runnables, retrievers and tools | Keep services and graph layouts out of components |
| `schemas/` | Graph state, tool inputs, structured output and interrupt payloads | Keep services and graph layouts out of data contracts |
| `config/` | Typed settings, YAML and `graph_layout/` | Only layouts wire components to LLM services |
| `services/` | LLM runtimes, MCP server and Azure Functions | Adapters expose the application |
| `utils/` | Configuration loading, logging, secrets, storage, Ollama and RAG helpers | No imports from services, components or schemas |

```
core_ai_examples ──▶ frankstate
services.mcp ──▶ config.graph_layout ──▶ components, schemas, services.llm
services.functions ──▶ components, schemas, services.llm
config.settings ──▶ utils.secrets   (the only allowed importer)
```

The layouts are the exception on purpose: a `GraphLayout` wires core components to a
model, so it must see both. Components and schemas never import layouts back. Before
this rule `services` and the examples imported each other in six files, and the only
way to import either was the editable install's `.pth` file: a fresh checkout without
`uv sync` could not run a single example test. `tests/unit_test/examples/config/test_layer_imports.py`
scans the imports and fails the PR that reintroduces a cycle.

The wheel is frozen at the artifact level: `tests/integration_test/test_wheel_contents.py`
builds it and checks the package roots, type marker, runtime requirements and absence
of installation extras. The reference application can depend on the SDK; the SDK
has no dependency on the application.

## The `frankstate` package

The root exports one name, `WorkflowBuilder`; every other contract is imported from
its concrete module. The `entity` and `managers` packages export nothing, so the root
never becomes an import bucket.

```
src/frankstate/
├── workflow_builder.py      WorkflowBuilder(layout, workflow): native compile, to_mermaid(compiled)
├── entity/
│   ├── graph_layout.py      GraphLayout: build_runtime() then layout()
│   ├── node.py              BaseNode, SimpleNode, NativeNode, CommandNode, ToolGraphNode
│   ├── edge.py              SimpleEdge, ConditionalEdge, SequenceEdge
│   ├── statehandler.py      StateEnhancer, StateEvaluator, StateCommander
│   └── runnable_builder.py  RunnableBuilder, PromptMixin, RetrieverMixin
└── managers/
    ├── node_manager.py      NodeManager
    └── edge_manager.py      EdgeManager
```

`entity` is what you declare; `managers` is how it is serialized into LangGraph;
`WorkflowBuilder` orchestrates.

## Assembly lifecycle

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

Pass a `GraphLayout` class as `layout=` and a fresh LangGraph `StateGraph` as
`workflow=`. Construction instantiates the layout, builds its runtime and registers
its declarations on the supplied graph. `builder.layout` and `builder.workflow`
expose those same instances. The constructor uses local managers to prepare all
registrations before the first graph mutation. `builder.workflow` is a read-only
reference to a mutable graph. Edit that graph before compilation; changing layout
attributes after construction does not register new declarations.

Registration mutates the graph in place. If it fails, discard the partially
registered graph and retry with a new one. External effects of `build_runtime()`
can run again. A compilation error leaves the assembled graph available for
correction. `builder.compile` is the graph's bound `compile` method and preserves
policies applied with `builder.workflow.set_node_defaults(...)`.
In LangGraph 1.3.6 a default `error_handler` can register an internal node during
compilation, causing a second compile to fail. Use a fresh builder in that case.

Constructing the builder runs two layout phases, each at most once per instance.
Create the builder at application startup to avoid loading dependencies during import:

1. `build_runtime() -> dict[str, Any]` builds the heavy dependencies (models,
   retrievers, agents). Keys must match annotations on the concrete layout and
   its layout ancestors. Each name counts once. Layouts and handlers read only
   the keys of `typing_extensions.get_annotations(..., format=Format.STRING)`.
   This includes `ClassVar`. Leave constants unannotated to exclude them.
   On Python 3.12 and 3.13 quote unresolved references or defer annotations.
   Unrelated mixins do not declare dependencies. The logger, lifecycle fields,
   methods and properties are reserved. Node and edge objects belong in `layout()`.
2. `layout() -> None` declares nodes and edges as instance attributes.
   Replacing a dependency with declarations or adding new declarations to
   a dependency list fails before registration. Existing lists remain excluded.

Discovery reads direct instance attributes and one level of lists and tuples in
declaration order. It skips runtime fields, dictionaries, generators and nested
collections. Declare each object once: `get_nodes()` and `get_edges()` already
include flat collections, so adding them again in an override duplicates them.
For an explicit dictionary of edges, an override may return
`[*super().get_edges(), *self.routes.values()]`. A `RunnableBuilder` remains
available as a direct attribute even when injected by `build_runtime()`.
Use runtime context for request-specific data because compilations share dependencies.
Keep invocation state in graph channels. Shared clients must support concurrent
use; create a fresh builder for each independent set of dependencies.

## Entity contracts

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

| Layout declaration | frankstate handler | Result | LangGraph responsibility |
| --- | --- | --- | --- |
| `SimpleNode(enhancer=...)` | `StateEnhancer.enhance` | Partial update, `Command` or `None` | Run `action` and apply reducers |
| `NativeNode(name=..., action=...)` | Original callable, runnable or compiled subgraph | Native result | Preserve identity, injection and subgraph discovery |
| `CommandNode(commander=...)` | `StateCommander.command` | `Command` | Run `action`, apply `update` and follow `goto` |
| `ConditionalEdge(evaluator=...)` | `StateEvaluator.evaluate`, routing function or `Runnable` | Key, multiple keys or `Send` | Run `path` and resolve destinations |
| `ToolGraphNode(tool_node=...)` | Original `ToolNode` | Tool results | Run the supplied `action` |
| `SimpleEdge(start_key, end_key)` | Direct connection | One edge or join | Schedule the target after all sources finish |
| `SequenceEdge(nodes)` | Ordered node declarations | One static edge per adjacent pair | Schedule each successor |

`GraphLayout`, `SequenceEdge` and `NodeManager` use `BaseNode` as their shared
contract. Each concrete node implements the abstract `action` property.
The manager passes that action directly to `add_node()` and checks local
diagram targets for `CommandNode` before registration.

The handler classes are independent of the graph schema. Annotate the first
argument of the concrete method with the input it reads. For example,
`evaluate(self, state: MessagesState)` can serve both `SharedState` and `RAGState`.
The abstract methods require a positional state argument and constrain the return
type. Concrete methods name and type the state and injection parameters. Managers
pass those methods directly to LangGraph. Registration does not statically check
the compatibility of a concrete handler's input with the graph schema.
Handlers can declare `required_state_keys = ("question",)` and layouts can
call `Handler.validate_state_keys(available_keys)` against known input keys.
The default tuple is empty. A graph schema alone cannot determine inputs from
`Send`, private channels, subgraphs or node-specific schemas. Check optional
values at invocation. Enhancers may return dictionaries, `Command`, `None`
or an awaitable of these. `Mapping[str, Any]` allows `TypedDict` overrides.
LangGraph validates the actual update and may reject mappings such as `UserDict`.

Type checkers infer state, context, input and output from the supplied `StateGraph`
and preserve them on `builder.compile()` without explicit builder type arguments.

### Sequence registration

`GraphLayout.get_edges()` returns `Sequence[SimpleEdge | ConditionalEdge | SequenceEdge]`.
`SequenceEdge` takes one `Sequence[BaseNode]` and stores a tuple of at least two
nodes with distinct names. `get_nodes()` lists direct declarations, including
flat collections. The builder registers those first, then adds sequence-only
nodes in first appearance order. Only references to the same instance may reuse
a name. Duplicate direct declarations still fail.

`EdgeManager` expands each sequence in place. `SequenceEdge([a, b, c])` produces
`SimpleEdge(a.name, b.name)` and `SimpleEdge(b.name, c.name)`. Native
`add_sequence()` would also register actions, so the builder uses the existing
`add_node()` and `add_edge()` paths to preserve options and bound methods.
Entry and exit are explicit. A branch or command at `b` can schedule another
target alongside `c`. End the sequence at `b` for exclusive routing.

### Routing and visualization

`ConditionalEdge(source, evaluator, path_map=None, **kwargs)` accepts positional or named
arguments, just like `SimpleEdge`. The manager passes the function, bound method or runnable
directly to `add_conditional_edges`. Map semantic keys to nodes with a dictionary,
list possible destination names, or omit the map to let LangGraph infer a
`Literal` return type. Return a list to select multiple targets, or `Send`
objects to supply distinct inputs. `SimpleEdge(["a", "b"], "join")` registers
one synchronization point. Two individual edges can trigger separate runs.

LangGraph identifies branches by source and method name. Two methods named
`evaluate` from one source collide even on different instances. For independent
decisions, pass functions with distinct names:

```python
def quality(state: State) -> Literal["grade"]:
    return "grade"

async def compliance(state: State) -> Literal["review"]:
    return "review"

branches = [ConditionalEdge("process", quality), ConditionalEdge("process", compliance)]
```

Each function keeps
its input schema, injected parameters and sync or async behavior.

A commander updates state and chooses a destination in one call. Declare at
least one route across `destinations` (local) and `parent_destinations`
(immediate parent). Set `_destinations` and `_parent_destinations` on the
commander or override their properties. For example, local routes might be
`{"approve": "tools", "reject": "agent"}`.
Keys and values must be non-blank strings. `CommandNode` captures unique targets
in declaration order when created. A layout may supply
`destinations={"tools": "Approved", "agent": "Rejected"}` or a tuple covering
exactly those targets. `Command.goto` controls execution. Missing declarations
can make Mermaid show only `END` for a dynamic `Command[str]`. Adding a static
edge to compensate would also schedule its target.

For a parent-only command, `CommandNode` supplies an empty local tuple to
prevent inference of external targets from `Command[Literal[...]]`. Register
the compiled child as `NativeNode("child", child, destinations=("writer",))`
in the parent to draw the external route. With mixed routing, an expanded
diagram may draw the parent edge from a child exit rather than the actual
commander. Test both outcomes. LangGraph receives `Command` and `Send`
unchanged; the route maps do not restrict execution.
Treat the route map as stable. The diagram cannot enforce a review policy:
test the pending node at the interrupt and verify that rejection skips the tool.

`builder.to_mermaid(compiled, xray=True)` forwards graph drawing options to
`compiled.get_graph()` and keeps interrupt markers. `with_metadata=True`
includes the original node labels. Neither operation recompiles the graph.

### Runnable and handler configuration

`RunnableBuilder` is the LCEL contract: implement `_configure_runnable()`, get a cached
`runnable` with `invoke`/`ainvoke`/`stream`/`astream`, which forward `**kwargs` (such as
`config=`) to the runnable. `PromptMixin` demands a `_build_prompt()` hook;
`RetrieverMixin` builds a retriever lazily from a `vectordb` or takes a pre-built one.
An explicit retriever takes precedence. The chat model is optional and the
`model` property raises `ValueError` on access if missing. Embedding builders
can require their own `Embeddings` instance. Pure transformations need neither.

`StateEnhancer` and `StateEvaluator` take keyword arguments beyond `runnable_builder`
and set them as attributes, so a layout configures a node (`retriever=`, `strict=True`)
on the line that declares it. The subclass declares each accepted keyword with a class
annotation, the same rule `GraphLayout` applies to its runtime keys; an undeclared name
is a `TypeError` at the layout line instead of a missing attribute at the first run.
Require mandatory dependencies in a typed subclass constructor and assign them
directly without repeating class annotations. The names `runnable`, `enhance`,
`evaluate`, `required_state_keys` and `validate_state_keys` cannot be injected.
Validation happens before calling
`runnable_builder.get()`, which can initialize the shared chain during assembly.

Node callables are the bound `enhance`/`command`/`evaluate` methods, so LangGraph's
injection by parameter name applies: a subclass that declares `runtime`, `config`,
`writer` or `store` receives it. `ToolGraphNode` takes `langgraph.prebuilt.ToolNode`,
the class's canonical home. If the wrapped node has no name and there is no
explicit override, the graph uses LangGraph's default name, `tools`.

## The `kwargs` seam

Both managers return `(args, kwargs)` pairs. The
builder unpacks each pair into the corresponding method on the supplied graph.

| Declaration | Method | Arguments supplied positionally by the manager |
| --- | --- | --- |
| Node | `add_node` | `node`, `action` |
| `SimpleEdge` | `add_edge` | `start_key`, `end_key` |
| `ConditionalEdge` | `add_conditional_edges` | `source`, `path`, `path_map` |

`add_node()` accepts deprecated options through `**kwargs` and can silently
ignore typos. `BaseNode` checks names against the installed method's explicit
keyword-capable parameters at declaration and again before registration,
reserving `node` and `action` in forwarded options.

Edges pass options directly to LangGraph. During assembly, `add_edge()` and
`add_conditional_edges()` reject unknown keywords and duplicate arguments such
as `path`. `ConditionalEdge` checks that the resolved path is callable or a `Runnable` when
the edge is declared. Edges are ordinary objects with identity equality. Construct
a new edge to change endpoints while forwarding `**edge.kwargs` as needed.

Consumers configure schemas directly on `StateGraph` and compilation options on
its native `compile` method.
Handlers validate their own kwargs against class annotations at construction.

## Runtime constraints

The build backend uses `setuptools>=80` and `setuptools-scm>=9,<11` for
Git-derived versions. `python-semantic-release==10.7.0` belongs to the `release`
group, which `dev` includes. Release automation stays in `.github/scripts/`
outside the wheel and sdist.

Python `>=3.12.3`; `langchain-core>=1.6,<2`, `langgraph>=1.3,<2`, `pydantic>=2.13,<3`,
`typing-extensions>=4.14.1`.
Local development, quality checks and MCP use 3.13. CI exercises the package
with the lock on 3.12, 3.13 and 3.14.
`make compatibility` tests the installed wheel on 3.13 against the dependency
floors, LangGraph 1.3.0 with Core 1.9.0 and Pydantic 2.14.0, and the newest
compatible releases in isolated environments.
Major-bounded ranges, never `==`: the package introspects LangGraph signatures instead
of hardcoding them, so a LangGraph minor does not need a `frankstate` release, and a
library that pins exact versions cannot be installed next to anything else.
The [PEP 735](https://peps.python.org/pep-0735/) dependency groups `examples`,
`azure`, `databricks` and `mcp` belong to the checkout. They share `uv.lock` with the SDK
and stay out of the wheel's dependency metadata. The [install profiles](examples.md#setup)
keep cloud SDKs out of local examples. Azure runs on Python 3.13; Databricks uses
3.12 because Unity Catalog pulls in `databricks-connect` 17.0.x. Only the
Databricks profile brings in `langchain-classic` transitively.

These minimum versions apply only to the example profiles:

| Profile or component | Direct requirements |
| --- | --- |
| Graphs and configuration | `langchain>=1.7.1,<2`, `langgraph>=1.3.6,<2`, `PyYAML>=6.0.5`, `pydantic-settings>=2.16.4` |
| Oak and notebooks | `requests>=2.34.2`, `langchain-ollama>=1.2.0`, `ipykernel>=7.4.0` |
| RAG and PDF indexing | `langchain-chroma>=1.2.0`, `Pillow>=13.0.0`, `tenacity>=9.2.1`, `unstructured[pdf]>=0.27.40` |
| Azure clients and tracing | `azure-keyvault-secrets>=4.12.0`, `azure-identity>=1.27.1`, `azure-storage-blob>=12.31.1`, `langchain-azure-ai[opentelemetry]>=1.4.3`, `azure-monitor-opentelemetry>=1.8.13` |
| Databricks | `databricks-langchain>=0.23,<1` |
| MCP | `langchain[mcp]>=1.7.1,<2`, `fastmcp>=4.2.12,<5` |

The examples use `azure-search-documents>=12.1,<13`. The SDK accepts the index
JSON as a mapping and supplies the vector query discriminator during serialization.
The Functions container on Python 3.12 uses `azure-functions>=1.26,<2`.
Python 3.13 and later use `azure-functions>=2.4,<3`.

The local retriever uses LangChain Core's `BaseRetriever` and `BaseStore`.
Chroma ranks summaries, and each unique parent ID resolves to a JSON document
on disk. Existing files with a LangChain constructor envelope remain readable.

## Invariants

1. `frankstate` imports nothing from this repository.
2. The root exports only `WorkflowBuilder`.
3. Layout declaration order is the topology; discovery is by type.
4. `build_runtime()` and `layout()` run at most once per instance.
5. Nodes and edges forward native options as `**kwargs`. The builder exposes the supplied graph and its native `compile` method.
6. The build returns an official LangGraph graph; there is no second runtime.
7. `core_ai_examples.config.settings` is the only entry point to configuration paths and secrets.
