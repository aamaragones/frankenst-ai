---
type: Guide
title: Reference examples
description: Run the offline Pokédex and agent layouts, choose an install profile, configure tools and logging, review tool calls and deploy the MCP and Azure Functions services.
tags: [examples, layouts, ollama, azure, langgraph, interrupt, mcp, logging]
generated:
    by: OpenCode/gpt-6.3-astra
    at: "2026-12-30T17:12:25Z"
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
| `examples` | LangChain 1.7.1+, LangGraph 1.3.6+, Ollama, local RAG, OpenAI Responses, HTTPX, Starlette and the notebook kernel | base for all profiles |
| `azure` | Foundry, AI Search, Key Vault, Blob Storage, tracing and Functions | `examples` |
| `databricks` | `databricks-langchain>=0.23,<1`, Databricks OpenAI, MLflow and Unity Catalog | `examples` |
| `mcp` | `langchain[mcp]>=1.7.1,<2` (`MCPAdapter`) and `fastmcp>=4.2.12,<5` | `examples` |

Choose at most one optional group per environment. Databricks and FastMCP
require incompatible MCP versions. All profiles share the local examples.

The shipped `launch` keys point at Ollama, so local examples need no cloud account:

```bash
ollama pull qwen3.5:9b-q4_K_M && ollama pull embeddinggemma
```

The model names come from the yaml, not from this page: when they diverge the yaml is
right. Only the optional PDF ingestion path needs `poppler-utils` and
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
The evolution graph finishes with `FormatEvolutions`;
the move graph finishes with `ListMoves` and returns `{"moves": ["Scratch", "Ember"]}`.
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

### Local Responses server

The [Oak Router lesson](../research/demo_conditional_routing_oak_router.ipynb)
uses HTTPX's ASGI transport for an offline run. To try the same application
over HTTP, run this from the checkout with the examples environment active:

```bash
PYTHONPATH=src python -m uvicorn core_ai_examples.services.responses.pokedex:create_app --factory --host 127.0.0.1
```

Keep this unauthenticated demo on loopback. `POST /v1/responses` accepts
`model` (the configured `POKEDEX_TARGET`), one user message in `input` and
optional `stream: true`. The handler awaits the complete lookup, then sends
JSON or splits the answer into SSE text deltas and a completion event.
This illustrates transport framing after the deterministic lookup finishes.

### Databricks Model Serving

The [bilingual Pokédex](../research/demo_responses_bilingual_pokedex.ipynb)
exercises `ResponsesAgent.predict` offline. Send one user message with a species
and `extra_body={"custom_inputs": {"language": "es"}}`. `language` is required
and accepts `en` or `es`. `POKEDEX_TARGET` selects the logical endpoint name.
`AsyncDatabricksOpenAI` sends `custom_inputs` alongside `model` and `input`
to `/serving-endpoints/responses`. The lesson intercepts HTTP before network I/O.
Live serving and streaming remain unverified.

The [Oak Router lesson](../research/demo_conditional_routing_oak_router.ipynb)
uses a separate ASGI test endpoint at `/v1/responses` in the local profile.
It accepts a single species without startup parameters. Help and moves stay
local; errors from the served evolution branch propagate to the caller.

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

| Layout | What the workflow does | Class | Pattern | Needs |
| --- | --- | --- | --- | --- |
| [`pokedex_lookup`](../research/demo_state_enhancers_pokedex_lookup.ipynb) | Looks up a Pokémon by name and lists its next evolutions. | `PokedexLookupLayout` | Project internal state with `input_schema` and `output_schema` | Local data only |
| [`pokedex_moves`](../research/demo_state_enhancers_pokedex_lookup.ipynb) | Lists the moves recorded for a Pokémon in the local Pokédex. | `PokedexMovesLayout` | Reuse lookup handlers across independent graphs | Local data only |
| [`oak_router`](../research/demo_conditional_routing_oak_router.ipynb) | Delegates a trainer’s question to the evolution or moves workflow, or offers help. | `OakRouterLayout` | Reuse compiled Pokédex subgraphs as `NativeNode` actions and select a branch from `START` | Local data only |
| [`pokemon_profile`](../research/demo_parallel_join_pokemon_profile.ipynb) | Combines a Pokémon’s types and evolution options into one profile. | `PokemonProfileLayout` | Join parallel branches of unequal length with one `SimpleEdge` | Local data only |
| [`team_scout`](../research/demo_dynamic_send_team_scout.ipynb) | Inspects each team slot and flags unknown species without losing duplicates. | `TeamScoutLayout` | Dispatch with `Send`, collect with a reducer and limit `max_concurrency` | Local data only |
| [`gym_team_planner`](../research/demo_map_reduce_gym_team_planner.ipynb) | Picks up to three known Pokémon for a Water, Grass or Fire gym. | `GymTeamPlannerLayout` | Collect parallel scores with `Annotated` and rank them once in `SelectTeam` | Local data only |
| [`league_review`](../research/demo_subgraphs_league_review.ipynb) | Publishes the selected species in rank order, keeping scores private to the planner. | `LeagueReviewLayout` | Register the compiled planner with `NativeNode`, inspect nested stream namespaces and project the public output | Local data only |
| [`bilingual_pokedex`](../research/demo_responses_bilingual_pokedex.ipynb) | Answers evolution questions in English or Spanish. | `BilingualPokedexLayout` | Validate agent startup data and retain language across a compiled lookup | Local graph; Databricks profile for the MLflow notebook |
| [`simple_oak`](../research/demo_tool_node_simple_oak.ipynb) | Oak uses tools to answer questions about evolutions and moves. | `SimpleOakLayout` | Follow a tool call through `ToolNode` and back to the agent | `model` |
| [`oak_human_loop`](../research/demo_interrupt_oak_human_loop.ipynb) | Oak asks for approval before running a sensitive tool. | `OakHumanLoopLayout` | Pause with `interrupt` and resume with approval or feedback | `low_model`, a checkpointer at `compile()` |
| [`local_vectorstore_rag`](../research/demo_multimodal_local_rag.ipynb) | Answers questions using text passages and original images from local PDFs. | `LocalVectorStoreAdaptiveRAGLayout` | Grade retrieved evidence and rewrite the query once if needed | Vision `model`, `embeddings` |
| [`ai_search_rag`](../research/demo_retry_policy_ai_search_rag.ipynb) | Answers questions using documents retrieved from Azure AI Search. | `AISearchAdaptiveRAGLayout` | Retry a transient search failure once with `RetryPolicy` | Azure profile, `model`, `embeddings`, `AZURE_SEARCH_*` |

The last column describes live execution. Use `make install-dev` for local
lessons, `make install-azure` for AI Search and `make install-databricks`
for MLflow. The optional MCP section in Simple Oak needs `make install-mcp`.
Skip cells tagged `live` for offline execution. Local multimodal RAG runs
the Ollama experiment by default. Simple Oak has an optional `run_ollama` cell.

### Reproduce the offline lessons

Run `make test` for local examples, `make test-azure` and `make test-databricks`
for their respective environments, and `make type test-mcp` after installing
the MCP profile in isolation. [Notebook tests](../tests/integration_test/test_example_notebooks.py)
execute each lesson in a fresh namespace, hide cloud configuration, block
external Python socket connections and compare the generated Mermaid files
byte for byte. The MCP demonstration uses a temporary loopback listener.
The Databricks exercise intercepts HTTP before network I/O. Use the
[README index](../README.md#pokémon-examples) to follow the teaching order.

Oak reads the local Pokédex by default. `random_movements` returns the recorded
moves in catalog order. Missing species return an empty list. To query PokéAPI
explicitly, instantiate `GetEvolutionTool(live=True)` or
`RandomMovementsTool(live=True)` and use `await tool.ainvoke(...)`.
Both live tools use HTTPX with ten-second timeouts. `POKEAPI_BASE_URL`
selects the HTTPS API root without a trailing slash. The default local tools
perform no network calls.

### Retrieval and retry limits

The offline multimodal RAG exercise indexes two field notes in a temporary
Chroma collection and deletes it in `finally`. Its embedding tracks species presence.
An empty or irrelevant result triggers one rewrite. A second miss ends at
`NoEvidence` and skips generation.

### EP003: multimodal retrieval on local Ollama

Open [local multimodal RAG](../research/demo_multimodal_local_rag.ipynb)
and run all cells with the local kernel and Ollama running.
This section uses `artifacts/rag_docs/EP003 - Ash Catches a Pokémon.pdf`,
Qwen for vision and generation, and embeddinggemma for vector search.
Unstructured's `fast` strategy partitions digital text. `pypdf` extracts
embedded frames directly. This path needs neither OCR nor layout model downloads.

`await aget_or_create_local_vectorstore(extraction_strategy="embedded", ...)` builds
the corpus on first use. Chroma persists passages and image captions in
`artifacts/.chromadb/` and the parent store keeps originals in `artifacts/.docstore/`.
Each hit points to a parent document. The first question searches the text
for the flying Pokémon Ash catches (Pidgeotto). The second searches image
captions and sends only the retrieved frame to the grader and answer model.
Inspect the displayed reflection in Caterpie's eye: the Moon is an inference.
The notebook checks that the visual answer received no text or caption.
Both calls use the same compiled graph. `configurable.search_kwargs` carries
the Chroma filter and result limit for that invocation.

Subsequent runs reuse both stores. `hi_res` remains the default strategy for
OCR and tables. Changing strategy, PDFs or embedding model does not invalidate
an existing index. For a fresh build, stop the kernel and move both directories
aside together. This also applies to older indexes without `content_type` on
their vectors, which cannot support the lesson's modality filters.

The AI Search lesson tests a timeout, invalid input and a persistent outage. Each search
gets at most two attempts, including the first. The Azure client's own retries
are disabled. A live run requires the Azure profile, `AZURE_SEARCH_SERVICE_ENDPOINT`,
`AZURE_SEARCH_API_KEY`, an existing `demo-rag-multimodal-index` and embeddings
compatible with the index. Use the multimodal RAG lesson for local retrieval.

Every example loads [config_nodes.yaml](../src/core_ai_examples/config/config_nodes.yaml)
with `load_node_registry()` in `build_runtime()`. Model-backed layouts also request
their clients through `LLMServices.launch().require(...)`. In `layout()`, each node
receives its registered name and metadata. Edges refer to the resulting node names.

For `type: native`, `metadata.action_kind` identifies a `callable`, `runnable` or
`subgraph`. Oak Router compiles `pokedex_lookup` and `pokedex_moves` in Python
and registers each as a node. Their `metadata.layout` values identify the child
workflows in traces. The help branch uses `OfferTrainerHelp`.

Use `SimpleNode` with a `StateEnhancer` for application state updates and
`StateEvaluator` for routing. Use `StateCommander` when one operation updates
state and chooses a destination. Keep independent calculations in pure functions.
`NativeNode` preserves the original action when integrating compiled graphs or
external runnables. All node kinds forward native LangGraph options.

[Team Scout](../research/demo_dynamic_send_team_scout.ipynb) and
[Gym Team Planner](../research/demo_map_reduce_gym_team_planner.ipynb)
use independent evaluators. Compare the roster input in `schemas/stategraph/`
with each worker's `Inspection` or `Matchup` in `schemas/payloads/`.
The planner injects `InspectMember` into `ScoreMatchup` and shares the same
catalog lookup. See [handler and schema boundaries](ways-of-working.md#handler-and-schema-boundaries).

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
[Oak router](../artifacts/layouts/oak_router.md),
[Pokémon profile](../artifacts/layouts/pokemon_profile.md),
[team scout](../artifacts/layouts/team_scout.md),
[gym team planner](../artifacts/layouts/gym_team_planner.md),
[league review](../artifacts/layouts/league_review.md),
[bilingual Pokédex](../artifacts/layouts/bilingual_pokedex.md),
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
await graph.ainvoke({"messages": [("user", "Which Pokémon evolves from Charmander?")]},
                    {"recursion_limit": 6})
```

`graph` is a native LangGraph `CompiledStateGraph`. This example uses the configured
chat model. For a first run without a model, use the [offline lookup](../README.md#run-a-first-graph-offline).

### Choose what to reuse

| What you want to share | Example | What to inspect |
| --- | --- | --- |
| A state update | [Pokédex](../research/demo_state_enhancers_pokedex_lookup.ipynb) | Compare the first two updates in the lookup and moves graphs. Each graph chooses its own final handler and output schema. |
| A calculation inside a worker | [Gym Team Planner](../research/demo_map_reduce_gym_team_planner.ipynb) | `ScoreMatchup` receives `InspectMember` as a dependency. Each `Send` includes the original slot so ties can be resolved independently of completion order. |
| A complete workflow | [Oak Router](../research/demo_conditional_routing_oak_router.ipynb) | Follow the decision from `START` to a `NativeNode` holding a compiled Pokédex graph. Compare the local route with the optional HTTP call. |
| A workflow with private intermediate state | [League Review](../research/demo_subgraphs_league_review.ipynb) | Compare child stream events with the parent checkpoint. The parent receives the selected roster; intermediate scores stay in the planner. |

Use `StateEvaluator` when a decision only selects destinations. A `ConditionalEdge`
also accepts a callable or a LangChain `Runnable` as its path. `path_map` translates
decision keys into registered node names. For an update and a routing decision in
one step, use `StateCommander` with `CommandNode`. See the
[routing contracts](architecture.md#routing-and-visualization).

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
paused = await graph.ainvoke({"messages": [("user", "Call dominate_pokemon for Kanto")]}, config)
if pauses := paused.get("__interrupt__"):
    print(pauses[0].value["question"], pauses[0].response_schema)
    await graph.ainvoke(Command(resume={"action": "feedback", "data": "Cancel"}), config)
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
  walkthrough now lives in [Simple Oak](../research/demo_tool_node_simple_oak.ipynb).
  The HTTP tools run whole workflows that need model or retrieval services.
  For offline discovery, Simple Oak uses a separate read-only
  [`server_pokedex`](../src/core_ai_examples/services/mcp/server_pokedex.py)
  over MCP Streamable HTTP. The notebook starts a temporary loopback server
  and connects `MCPAdapter(StreamableHttpTransport(url))` to `/mcp` to
  discover `get_evolution` and `score_matchup`.
  The notebook compares evolution via `ToolNode` and distinguishes a zero score
  from an unknown species. No Ollama, credentials or external service is needed.
  `make test-mcp` checks HTTP shutdown on normal exit and on a client error.
  For standalone use in the MCP environment, run
  `PYTHONPATH=src python -m core_ai_examples.services.mcp.server_pokedex`
  and pass the advertised URL to `StreamableHttpTransport`. Use a separate
  port if OakLang is already running (`FASTMCP_PORT`).
- **Azure Functions** (`src/core_ai_examples/services/functions/`): an EventGrid indexer
  and two MCP tools. The container copies `function_app.py` and `host.json` to
  `/home/site/wwwroot`. Blueprints use the same package imports in the checkout
  and in Azure. Local run: `make function-app-run`, then `make function-app-logs`.
