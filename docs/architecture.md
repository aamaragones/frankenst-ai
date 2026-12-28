---
type: Concept
title: Architecture
description: Repository layers and the dependency rule, the frankstate assembly lifecycle, entity contracts, the kwargs seam on nodes and on WorkflowBuilder, and the invariants the tests enforce.
tags: [architecture, frankstate, langgraph, layers, contracts]
generated:
    by: OpenCode/gpt-6.3-astra
    at: "2026-12-28T14:29:09Z"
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
├── workflow_builder.py      WorkflowBuilder(config, state_schema, **StateGraph kwargs): compile(**compile kwargs), to_mermaid()
├── entity/
│   ├── graph_layout.py      GraphLayout: build_runtime() then layout()
│   ├── node.py              BaseNode, SimpleNode, CommandNode, ToolGraphNode
│   ├── edge.py              BaseEdge, SimpleEdge, ConditionalEdge
│   ├── statehandler.py      StateEnhancer, StateEvaluator, StateCommander
│   └── runnable_builder.py  RunnableBuilder, PromptMixin, RetrieverMixin
└── managers/
    ├── node_manager.py      NodeManager
    └── edge_manager.py      EdgeManager
```

`entity` is what you declare; `managers` is how it is serialized into LangGraph;
`WorkflowBuilder` orchestrates.

## Assembly lifecycle

`compile()` runs `get_nodes()` → `NodeManager.add_nodes()` → `StateGraph.add_node()`
per node, then `get_edges()` → `EdgeManager` → `add_edge()` / `add_conditional_edges()`,
then `StateGraph.compile(**kwargs)` with whatever `compile()` received (`checkpointer`,
`interrupt_before`, `store`, `cache`, `name`). The result is a plain LangGraph graph.

A layout runs in two phases, each at most once per instance, so nothing happens at
import time:

1. `build_runtime() -> dict[str, Any]` builds the heavy dependencies (models,
   retrievers, agents). Every returned key must be an annotated class attribute and
   every annotated attribute must be returned, or construction fails there instead of
   at the first `compile()`.
2. `layout() -> None` declares nodes and edges as instance attributes.

Discovery is **by attribute type in declaration order**. Reordering two attributes
reorders the graph; renaming one changes nothing.

## Entity contracts

| Contract | Wraps | Returns | LangGraph call |
| --- | --- | --- | --- |
| `StateEnhancer.enhance(state)` | a node callable | partial state update or `Command` | `add_node()` |
| `StateEvaluator.evaluate(state)` | a routing callable | routing key, a list of keys, or `Send`s | `add_conditional_edges()` router |
| `StateCommander.command(state)` | routing + update | `Command` | node returning `Command` |

`SimpleNode` resolves to `enhancer.enhance`, `CommandNode` to `commander.command` and
injects `destinations` from the commander for rendering, `ToolGraphNode` wraps a native
`ToolNode` so it joins the same pipeline. `SimpleEdge` is `add_edge()`;
`ConditionalEdge(node_source, map_dict, evaluator)` is `add_conditional_edges()`.

`RunnableBuilder` is the LCEL contract: implement `_configure_runnable()`, get a cached
`runnable` with `invoke`/`ainvoke`/`stream`/`astream`, which forward `**kwargs` (such as
`config=`) to the runnable. `PromptMixin` demands a `_build_prompt()` hook;
`RetrieverMixin` builds a retriever lazily from a `vectordb` or takes a pre-built one.

`StateEnhancer` and `StateEvaluator` take keyword arguments beyond `runnable_builder`
and set them as attributes, so a layout configures a node (`retriever=`, `strict=True`)
on the line that declares it. The subclass declares each accepted keyword with a class
annotation, the same rule `GraphLayout` applies to its runtime keys; an undeclared name
is a `TypeError` at the layout line instead of a missing attribute at the first run.

Node callables are the bound `enhance`/`command`/`evaluate` methods, so LangGraph's
injection by parameter name applies: a subclass that declares `runtime`, `config`,
`writer` or `store` receives it. `ToolGraphNode` takes `langgraph.prebuilt.ToolNode`,
the class's canonical home. If the wrapped node has no name and there is no
explicit override, the graph uses LangGraph's default name, `tools`.

## The `kwargs` seam

`frankstate` is an assembler, so it never names a LangGraph option itself. Node
constructors accept native `add_node()` options (`metadata`, `retry_policy`,
`cache_policy`, `timeout`, `defer`, `error_handler`) as `**kwargs` and forward them
verbatim. `BaseNode.__init__` validates every key against `StateGraph.add_node()`'s
signature at construction, because the kwargs are stored and only reach `add_node()`
inside `compile()`, far from the typo. `WorkflowBuilder(config, state_schema, **kwargs)`
forwards to `StateGraph(...)` and validates the same way, for a different reason:
`StateGraph.__init__` accepts `**kwargs` for its deprecated aliases and swallows an
unknown name silently. `compile(**kwargs)` forwards to `StateGraph.compile(...)` without
validating, since that signature has no catch-all and Python already raises at the
call. New LangGraph options therefore work without a core change;
`test_workflow_builder_integration.py` asserts each one reaches the compiled graph.
Handler kwargs follow the same logic for the same reason: the value is read long after
the line that passed it, so the check against the class annotations happens there.

## Runtime constraints

The build backend uses `setuptools>=80` and `setuptools-scm>=9,<11` for
Git-derived versions. `python-semantic-release==10.7.0` belongs to the `release`
group, which `dev` includes. Release automation stays in `.github/scripts/`
outside the wheel and sdist.

Python `>=3.12.3`; `langchain-core>=1.6,<2`, `langgraph>=1.2,<2`, `pydantic>=2.13,<3`.
Major-bounded ranges, never `==`: the package introspects LangGraph signatures instead
of hardcoding them, so a LangGraph minor does not need a `frankstate` release, and a
library that pins exact versions cannot be installed next to anything else.
The [PEP 735](https://peps.python.org/pep-0735/) dependency groups `examples`,
`databricks` and `mcp` belong to the checkout. They share `uv.lock` with the SDK
and stay out of the wheel's dependency metadata. The [install profiles](examples.md#setup)
select one of the two incompatible MCP dependency ranges.

The examples use `azure-search-documents>=12.1,<13`. The SDK accepts the index
JSON as a mapping and supplies the vector query discriminator during serialization.
`azure-functions==1.25.0` supports all tested Python versions (3.12–3.14).
Version 1.26 requires Python below 3.13, while 2.x requires at least 3.13.

## Invariants

1. `frankstate` imports nothing from this repository.
2. The root exports only `WorkflowBuilder`.
3. Layout declaration order is the topology; discovery is by type.
4. `build_runtime()` and `layout()` run at most once per instance.
5. Native LangGraph options travel through `**kwargs`: `add_node()`'s on nodes, `StateGraph`'s and `compile()`'s on `WorkflowBuilder`.
6. The build returns an official LangGraph graph; there is no second runtime.
7. `core_ai_examples.config.settings` is the only entry point to configuration paths and secrets.
