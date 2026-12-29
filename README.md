# 🧟 Frankenst-AI | LangGraph Patterns

**Frankenst-AI** is a modular, scalable structure for LangGraph, built on design
patterns rather than a new runtime. Nodes, conditional edges, command routing and LCEL
builders are independent, reusable contracts; a declarative `GraphLayout` wires them;
`WorkflowBuilder` registers the layout on a `StateGraph` supplied by the caller.

The published package is **`frankstate`** (`src/frankstate/`). Everything else in this
repository, the layouts, components, model services and Azure integrations, is one
concrete way to consume it and is not part of the wheel.

## Install

```bash
uv add frankstate                 # the package only; API notes in README-pypi.md
```

```bash
git clone https://github.com/aamaragones/frankenst-ai && cd frankenst-ai
make install-dev                                # the repository with the examples (+ databricks)
make install-mcp                                # or with the MCP server and client (+ mcp) instead
make help                                       # every target
```

Requires Python 3.12.3+ and `uv`. The examples run against Ollama by default; see
[docs/examples.md](docs/examples.md) for the provider switch.

## [Documentation](docs/index.md)

| Page | Type | Description |
| --- | --- | --- |
| [architecture.md](docs/architecture.md) | Concept | Layers, the dependency rule, the `frankstate` assembly lifecycle, entity contracts and invariants |
| [SDK specifications](openspec/specs/) | OpenSpec | Observable contracts from entities through `WorkflowBuilder`; [contributor workflow](docs/ways-of-working.md#sdk-specifications) |
| [llm-services.md](docs/llm-services.md) | Concept | `config_llms.yaml` as the single provider entry point: one runtime per `launch` key, secrets through settings, `use_responses_api` |
| [examples.md](docs/examples.md) | Guide | The four layouts, the `databricks` / `mcp` install profiles, tools declared in `config_nodes.yaml`, the human-in-the-loop pause, logging, the MCP and Functions services |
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
├── main.py                       Render a layout: python main.py --layout simple_oak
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
