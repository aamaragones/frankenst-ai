# 🧟 Frankenst-AI | LangGraph Patterns

[![CI](https://github.com/aamaragones/frankenst-ai/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/aamaragones/frankenst-ai/actions/workflows/ci.yaml)
[![PyPI](https://img.shields.io/pypi/v/frankstate.svg)](https://pypi.org/project/frankstate/)
[![Python](https://img.shields.io/pypi/pyversions/frankstate.svg)](https://pypi.org/project/frankstate/)
[![License](https://img.shields.io/github/license/aamaragones/frankenst-ai.svg)](LICENSE)

**Build reusable workflows on native LangGraph.** Define each action once, wire
it into a `GraphLayout`, then let `WorkflowBuilder` register the layout on your
`StateGraph`. The compiled graph supports LangGraph streaming, checkpoints and
interrupts directly.

[SDK reference](README-pypi.md) · [11 hands-on notebooks](#pokémon-examples) · [12 graph diagrams](artifacts/layouts/)

The published package is **`frankstate`** (`src/frankstate/`). Everything else in this
repository, the layouts, components, model services and Azure integrations, is one
concrete way to consume it and is not part of the wheel.

## Install

```bash
uv add frankstate                 # the package only; API notes in README-pypi.md
```

```bash
git clone https://github.com/aamaragones/frankenst-ai && cd frankenst-ai
make install-dev                                # local examples with Ollama
make install-mcp                                # or with the MCP server and client (+ mcp) instead
make help                                       # every target
```

Requires Python 3.12.3+ and `uv`. Start with local data and scripted models.
See [the examples guide](docs/examples.md) for live prerequisites and profiles.

## Run a first graph offline

After `make install-dev`, run this from the repository root in a Bash shell.
The bundled Pokédex needs no model, server or credentials.

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
import asyncio
from langgraph.graph import StateGraph
from frankstate import WorkflowBuilder
from core_ai_examples.config.graph_layout.pokedex_lookup_graph import PokedexLookupLayout
from core_ai_examples.schemas.stategraph.pokedex import PokedexInput, PokedexOutput, PokedexState

workflow = StateGraph(PokedexState, input_schema=PokedexInput, output_schema=PokedexOutput)
graph = WorkflowBuilder(layout=PokedexLookupLayout, workflow=workflow).compile()
answer = asyncio.run(graph.ainvoke({"query": "Charmander"}))
assert answer["evolutions"] == ["Charmeleon"]
print(answer)
PY
```

In a notebook, use `await graph.ainvoke(...)` directly. The
[first lesson](research/demo_state_enhancers_pokedex_lookup.ipynb) shows each
state update and reuses the lookup steps in a second graph that returns moves.

## Pokémon examples

| Lesson | Notebook |
| --- | --- |
| Share lookup handlers and project outputs | [Pokédex and moves](research/demo_state_enhancers_pokedex_lookup.ipynb) |
| Invoke tools locally and over MCP Streamable HTTP | [Simple Oak](research/demo_tool_node_simple_oak.ipynb) |
| Pause, approve or reject a sensitive action | [Oak human review](research/demo_interrupt_oak_human_loop.ipynb) |
| Retrieve original passages and frames | [Local multimodal RAG](research/demo_multimodal_local_rag.ipynb) |
| Retry transient failures in the Azure profile | [AI Search RAG](research/demo_retry_policy_ai_search_rag.ipynb) |
| Route to compiled subgraphs and compare Responses HTTP | [Oak Router](research/demo_conditional_routing_oak_router.ipynb) |
| Join parallel branches of unequal length | [Pokémon profile](research/demo_parallel_join_pokemon_profile.ipynb) |
| Dispatch one worker per slot | [Team Scout](research/demo_dynamic_send_team_scout.ipynb) |
| Aggregate scores and rank candidates | [Gym Team Planner](research/demo_map_reduce_gym_team_planner.ipynb) |
| Trace nested updates and isolate child state | [League Review](research/demo_subgraphs_league_review.ipynb) |
| Validate `custom_inputs` with MLflow in the Databricks profile | [Bilingual Pokédex](research/demo_responses_bilingual_pokedex.ipynb) |

## [Documentation](docs/index.md)

| Page | Type | Description |
| --- | --- | --- |
| [architecture.md](docs/architecture.md) | Concept | Layers, the dependency rule, the `frankstate` assembly lifecycle, entity contracts and invariants |
| [SDK specifications](openspec/specs/) | OpenSpec | Observable contracts from entities through `WorkflowBuilder`; [contributor workflow](docs/ways-of-working.md#sdk-specifications) |
| [llm-services.md](docs/llm-services.md) | Concept | `config_llms.yaml` as the single provider entry point: one runtime per `launch` key, secrets through settings, `use_responses_api` |
| [examples.md](docs/examples.md) | Guide | Start with the [offline Pokédex](research/demo_state_enhancers_pokedex_lookup.ipynb), then explore agents, human review, RAG and provider profiles |
| [ways-of-working.md](docs/ways-of-working.md) | Guide | `make ci`, Conventional Commits and what each type releases, the PR standard, the comment-ratio and OKF rules |
| [release.md](docs/release.md) | Runbook | Branch protection, release eligibility, GitHub Releases and PyPI recovery |

The [documentation bundle](docs/index.md) follows
[Open Knowledge Format v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md).
See [Ways of Working](docs/ways-of-working.md#documentation) for authorship and review rules.

The package's own API reference is [README-pypi.md](README-pypi.md), which is also the
PyPI long description. Contribution rules are in [CONTRIBUTING.md](CONTRIBUTING.md);
vulnerability reporting in [SECURITY.md](SECURITY.md); license in [LICENSE](LICENSE).

## Repository structure

```
frankenst-ai/
├── main.py                       Reserved for the example application entry point
├── pyproject.toml                Package metadata, repository dependency groups and tool configuration
├── Makefile                      The single command interface; CI calls only its targets
├── src/
│   ├── frankstate/               The published wheel (entity/, managers/, workflow_builder.py)
│   └── core_ai_examples/         Reference application
│       ├── components/           Nodes, edges, runnables, tools and retrievers
│       ├── config/               Settings, YAML configuration and graph_layout/
│       ├── schemas/              Graph state, tool inputs, structured output and review contracts
│       ├── services/             LLM runtimes, MCP server and Azure Functions
│       └── utils/                Config loader, logger, secrets backend, storage, Ollama and RAG helpers
├── tests/                        unit_test/frankstate (the slice) and unit_test/examples (mirrors the rest); integration_test/ freezes the wheel
├── docs/                         OKF v0.3 bundle rooted at index.md
├── research/                     Exploratory notebooks; not part of the suite
└── artifacts/                    Rendered layout diagrams and sample documents
```
