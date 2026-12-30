---
type: Guide
title: Reference examples
description: Run the offline Pokédex and agent layouts, choose an install profile, configure tools and logging, review tool calls and deploy the MCP and Azure Functions services.
tags: [examples, layouts, ollama, azure, langgraph, interrupt, mcp, logging]
generated:
    by: OpenCode/gpt-6.3-astra
    at: "2026-12-29T19:06:16Z"
---

# Reference examples

Everything outside `src/frankstate/` is one concrete way to consume the package. It is
not installed by `uv add frankstate`; clone the repository for it. The layer roles
are in [architecture.md](architecture.md); the model configuration in
[llm-services.md](llm-services.md).

## Setup

```bash
make install-dev    # local examples + dev in .venv
make install-azure  # optional, separate .venv-azure
make install-databricks  # optional, separate .venv-databricks
# Alternatively, for the MCP server and client:
make install-mcp    # examples + mcp + dev
cp .env.example .env                            # only the variables your provider needs
```

The checkout uses PEP 735 groups. If you previously installed the extras from
`frankstate` 0.3.0, use one of the two Make targets above in a clone instead.
For the providers alone, run `uv sync --frozen --no-default-groups --group examples`.

| Group | Adds | Combines with |
| --- | --- | --- |
| `examples` | LangChain 1.7.1+, LangGraph 1.3.6+, Ollama, local RAG and the notebook kernel | base for all profiles |
| `azure` | Foundry, AI Search, Key Vault, Blob Storage, tracing and Functions | `examples` |
| `databricks` | `databricks-langchain>=0.23,<1` and Unity Catalog | `examples` |
| `mcp` | `langchain[mcp]>=1.7.1,<2` (`MCPAdapter`) and `fastmcp>=4.2.12,<5` | `examples` |

Choose at most one optional group per environment. Databricks and FastMCP
require incompatible MCP versions. All profiles share the local examples.

The shipped `launch` keys point at Ollama, so local examples need no cloud account:

```bash
ollama pull gemma4:e4b-it-qat && ollama pull embeddinggemma
```

The model names come from the yaml, not from this page: when they diverge the yaml is
right. Document processing for the RAG layouts also needs `poppler-utils` and
`tesseract-ocr` from the system package manager.

## First lesson: state projection with a local Pokédex

After `make install-dev`, open [demo_state_enhancers_pokedex_lookup.ipynb](../research/demo_state_enhancers_pokedex_lookup.ipynb)
with the `.venv` kernel. This lesson needs no Ollama process, downloads or credentials.

```mermaid
flowchart LR
    START --> normalize --> lookup --> format --> END
```

`StateGraph` accepts `{"query": "  cHaRmAnDeR  "}`. Inspect the normalized
key and the full record with `astream(stream_mode="updates")`. In a second run,
`ainvoke` returns only `{"found": true, "name": "Charmander", "evolutions": ["Charmeleon"]}`.
The output schema limits the final result; intermediate updates remain visible.

The notebook then builds a second graph for moves. Both graphs run the same
`NormalizeSpeciesName` and `LookupSpecies` state enhancers through `SimpleNode`.
The evolution graph finishes with `format_evolutions`;
the move graph finishes with `list_moves` and returns `{"moves": ["Scratch", "Ember"]}`.
The final cell saves [pokedex_lookup.md](../artifacts/layouts/pokedex_lookup.md)
and [pokedex_moves.md](../artifacts/layouts/pokedex_moves.md) from the compiled graphs.

The [local catalog](../src/core_ai_examples/utils/assets/pokedex.yaml) contains twelve
species, immediate evolution links, sample moves in a fixed order, base Attack
and Speed. Eevee has its three original branches. Flareon's missing Speed
represents unknown data. No level, damage or type modifiers apply in this lesson.
`found` distinguishes a final stage from a name outside the catalog.

## Isolated cloud demos

Select the indicated kernel and run from the repository root with `src` on
`PYTHONPATH`. Each demo reads the shared YAML and overrides only its in-memory
launch selection. Live calls require the corresponding credentials and endpoint
variables below. `make test-azure` and `make test-databricks` run offline.

### Azure Foundry

Use `.venv-azure` (Python 3.13) and Azure's default credential chain.

```python
from core_ai_examples.config.settings import get_settings
from core_ai_examples.services.llm.llm_services import LLMServices
from core_ai_examples.utils.config_loader import read_yaml

config = read_yaml(get_settings().config_llms_file_path)
config["launch"] = {"model": "azure_ai"}
model, = LLMServices.launch(config, force_reload=True).require("model")
print((await model.ainvoke("Name one evolution of Eevee.")).content)
```

### Databricks Model Serving

Use `.venv-databricks` (Python 3.12 for `databricks-connect` 17.0.x) and
the Databricks SDK authentication chain.

```python
from core_ai_examples.config.settings import get_settings
from core_ai_examples.services.llm.llm_services import LLMServices
from core_ai_examples.utils.config_loader import read_yaml

config = read_yaml(get_settings().config_llms_file_path)
config["launch"] = {"model": "databricks"}
model, = LLMServices.launch(config, force_reload=True).require("model")
print((await model.ainvoke("Name one evolution of Eevee.")).content)
```

## The layouts

| Layout | Class | Pattern | Needs |
| --- | --- | --- | --- |
| [`pokedex_lookup`](../research/demo_state_enhancers_pokedex_lookup.ipynb) | `PokedexLookupLayout` | `input_schema` / `output_schema`: inspect internal updates and verify the projected result | Local data only |
| [`pokedex_moves`](../research/demo_state_enhancers_pokedex_lookup.ipynb) | `PokedexMovesLayout` | Reuse the lookup handlers and return moves | Local data only |
| `simple_oak` | `SimpleOakLayout` | agent + tool loop | `model` |
| `oak_human_loop` | `OakHumanLoopLayout` | agent + human review before a sensitive tool | `low_model`, a checkpointer at `compile()` |
| `local_vectorstore_rag` | `LocalVectorStoreAdaptiveRAGLayout` | adaptive RAG over a local Chroma store | `model`, `embeddings` |
| `ai_search_rag` | `AISearchAdaptiveRAGLayout` | adaptive RAG over Azure AI Search | Azure profile, `model`, `embeddings`, `AZURE_SEARCH_*` |

The model-backed layouts follow the two-phase contract: `build_runtime()` asks
`LLMServices.launch().require(...)` for its clients and builds the runnable builders;
`layout()` declares nodes and edges, reading node names from `config_nodes.yaml` through
`load_node_registry()`. A typo in that yaml fails on load, not inside `compile()`.

Tools are declared by name in the same file: `OAKTOOLS_NODE.metadata.tools` is what the
agent binds, `HUMAN_REVIEW_NODE.metadata.sensitive_tools` what pauses for review, and
`SIMPLE_OAKTOOLS_NODE.metadata.tools` the review-free subset `simple_oak` uses. The names
are the tools' own (`name` in each `*Property`), and a declared name no tool carries
fails `build_runtime()`.

## Render a layout

Every notebook saves its compiled layouts as `artifacts/layouts/<layout_id>.md`
using `save_layout_diagram(layout_id, graph)`. GitHub renders the Mermaid block
directly. Re-running the notebook refreshes the same file. Browse
[Simple Oak](../artifacts/layouts/simple_oak.md),
[human review](../artifacts/layouts/oak_human_loop.md),
[local RAG](../artifacts/layouts/local_vectorstore_rag.md) or
[Azure AI Search](../artifacts/layouts/ai_search_rag.md), or call
`builder.to_mermaid(builder.compile(), with_metadata=True)` on a configured
`WorkflowBuilder` to inspect the topology in a notebook.

## Compile and invoke from code

```python
from langgraph.graph import StateGraph
from frankstate import WorkflowBuilder
from core_ai_examples.config.graph_layout.simple_oak_graph import SimpleOakLayout
from core_ai_examples.schemas.stategraph.stategraph import SharedState

builder = WorkflowBuilder(layout=SimpleOakLayout, workflow=StateGraph(SharedState))
graph = builder.compile()
graph.invoke({"messages": [("user", "Which Pokémon evolves from Charmander?")]})
```

`graph` is a native LangGraph `CompiledStateGraph`. The notebooks under `research/` walk
through each layout interactively; they are exploratory and not part of the suite.

## Human in the loop

`HumanReviewSensitiveToolCall` pauses with `interrupt(HumanReviewRequest, response_schema=
HumanReviewDecision)` when the agent calls a sensitive tool. Both schemas live in
`src/core_ai_examples/schemas/interrupt/human_review.py`: the request is what the reviewer
sees, the decision what they answer, validated by LangGraph before the node resumes.

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from core_ai_examples.config.graph_layout.oak_human_loop_graph import OakHumanLoopLayout

builder = WorkflowBuilder(
    layout=OakHumanLoopLayout,
    workflow=StateGraph(state_schema=SharedState),
)
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "002"}}
paused = graph.invoke({"messages": [("user", "dominate all the pokemon of Ireland")]}, config)
paused["__interrupt__"][0].value["question"]          # the HumanReviewRequest
paused["__interrupt__"][0].response_schema            # == HumanReviewDecision.model_json_schema()
graph.invoke(Command(resume={"action": "feedback", "data": "I meant Iceland"}), config)
graph.invoke(Command(resume={"action": "maybe"}), config)   # pydantic.ValidationError
```

`continue` releases the pending tool calls; `feedback` answers them with the reviewer's
text and sends the agent round again. [Run the review demo](../research/demo_interrupt_oak_human_loop.ipynb).

## Configuration and secrets

| Variable | Read by | Purpose |
| --- | --- | --- |
| `FRANK_CORE_PACKAGE_PATH` | `settings` | Source root (default `src/`); place custom YAML under `<root>/core_ai_examples/config/` |
| `AZURE_KEY_VAULT_NAME` | `settings` | Enables the Key Vault fallback for every `{secret: NAME}` and every flagged settings field; unset, a missing secret is a `LookupError` naming the variable |
| `AZURE_FOUNDRY_PROJECT_ENDPOINT`, `AZURE_INFERENCE_MODEL_NAME`, `AZURE_EMBEDDINGS_ENDPOINT`, `AZURE_EMBEDDINGS_MODEL_NAME` | `config_llms.yaml` | The `azure_ai` provider |
| `DATABRICKS_LLM_ENDPOINT`, `DATABRICKS_EMBEDDINGS_ENDPOINT` | `config_llms.yaml` | The `databricks` provider |
| `AZURE_SEARCH_SERVICE_ENDPOINT`, `AZURE_SEARCH_API_KEY` | `settings.azure`, the retriever tool | Azure AI Search for `ai_search_rag` and the Functions app |
| `AZURE_BLOB_STORAGE_NAME` | `core_ai_examples.utils.blob_storage` | Source PDFs for the indexer Function |

Values live in the environment or in `.env` at the repository root, which settings finds
from any working directory, never in yaml or Python. Any code that needs a secret calls
`get_settings().resolve_secret(NAME)`.

## Logging

`configure_logging()` completes the `config_logging.yaml` template at runtime.

| Variable | Default | Effect |
| --- | --- | --- |
| `LOG_LEVEL` | `INFO` | Root level |
| `LOG_TO_FILE` | `false` | Also write `logs/application.log` under the repository root; the folder is created on first use |

Prompts and payloads are logged at `DEBUG` only, so a production `INFO` log never
carries a system prompt.

## Services

- **MCP server** (`mcp` env): `make mcp-server` runs `core_ai_examples.services.mcp.server_oaklang_agent`
  on port 8000; the root `Dockerfile` runs the same process. A human-review pause ends
  the tool call with the review question, since nothing resumes it over MCP. The client
  side is `langchain.mcp.MCPAdapter`, in the [MCP tools demo](../research/demo_mcp_tools_oak_human_loop.ipynb).
- **Azure Functions** (`src/core_ai_examples/services/functions/`): an EventGrid indexer
  and two MCP tools. The container copies `function_app.py` and `host.json` to
  `/home/site/wwwroot`. Blueprints use the same package imports in the checkout
  and in Azure. Local run: `make function-app-run`, then `make function-app-logs`.
