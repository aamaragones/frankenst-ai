# Agent Context — frankenst-ai

Read this before touching code. Architecture and the dependency rule live in
`docs/architecture.md`, methodology in `docs/ways-of-working.md`, release mechanics in
`docs/release.md`. This file carries only what a change can break.

## Where things live (and what breaks)

| Path | Watch out for |
| --- | --- |
| `src/frankstate/` | The published wheel and the only public API. Any change is consumer-facing, and **the PR title's type is the version bump**: `feat` → minor, `fix` → patch, `!` → minor while 0.x. The root exports only `WorkflowBuilder`; `entity` and `managers` export nothing. The caller supplies `StateGraph`; `WorkflowBuilder` exposes its bound `compile` method. Nodes and edges forward native options as `**kwargs`. Handler kwargs are declared by class annotations on the subclass; frankstate raises only for what LangGraph cannot see |
| `openspec/specs/` | SDK contracts. Start with `README-pypi.md` and check behavior against code and tests. Follow `docs/ways-of-working.md#sdk-specifications` for changes. |
| `pyproject.toml` dependency groups | `databricks` and `mcp` are declared conflicting (`mcp<2` vs `mcp>=2`): sync one, never both. `make install-dev` is the quality env, `make install-mcp` the MCP env; `uv export --all-groups` fails by design |
| `src/core_ai_examples/config/settings.py` | The one door to configuration paths **and secrets**. `resolve_secret(name)` is how any code reaches a secret (env, then `.env`, then Key Vault only when `AZURE_KEY_VAULT_NAME` names one; otherwise a `LookupError` naming the variable); flagged `AzureSettings` fields fall back the same way. It imports `core_ai_examples.utils.secrets` and nothing else imports it |
| `src/core_ai_examples/config/config_llms.yaml` | Data, never code: kwargs and `{secret: NAME}` names. One runtime per `launch` key; a key without its `<provider>.<kind>` section fails at launch, on purpose. `use_responses_api` is declared here per section, not defaulted in Python. `launch()` builds every key at once, so the shipped file keeps every key on `ollama`: `databricks` only works in an env synced with that group |
| `src/core_ai_examples/config/config_nodes.yaml` | `metadata.tools` / `metadata.sensitive_tools` are the binding between layouts and tools, by the tools' own `name`s (set in each `*Property`). A name no tool carries fails `build_runtime()`. `SIMPLE_OAKTOOLS_NODE` never lists a sensitive tool: `simple_oak` has no review node |
| `src/core_ai_examples/schemas/interrupt/human_review.py` | `HumanReviewRequest` is what the pause shows, `HumanReviewDecision` what `Command(resume=...)` must satisfy. The notebook's resume payloads and `server_oaklang_agent.py` read these two |
| `src/core_ai_examples/services/llm/llm_services.py` | Homologous to `channel-planning`'s copy. This one adds the `azure_ai` provider and resolves secrets through `settings.resolve_secret` (env, `.env`, then Key Vault when named); that one has `ollama` + `databricks` and resolves through `utils.secrets` with a Databricks scope. A shared fix goes to both |
| `src/core_ai_examples/config/graph_layout/` | A layout wires components to `core_ai_examples.services.llm`. Components and schemas cannot import layouts or services; `test_layer_imports.py` enforces this |
| `src/core_ai_examples/` | Reference and integration layers outside the wheel. `tests/integration_test/test_wheel_contents.py` fails if they leak. Structural changes here are `chore(<layer>)` and do not affect release selection |
| `src/core_ai_examples/components/runnables/structured_grade_document/` | Branches on `getattr(model, "use_responses_api", False)`: `/v1/responses` rejects `response_format`, so it binds `text.format` and parses. Do not collapse the two routes |
| `CHANGELOG.md`, `[project].dynamic` | Keep historical notes intact. Python Semantic Release tags the squash commit; setuptools-scm supplies the version. New notes live in GitHub Releases |
| `.github/workflows/release.yaml`, environment `release` | Both names are bound to the PyPI trusted publisher. Keep `--no-commit`: required checks rejected the old direct push on 0.3.0 |
| `.github/scripts/comment_ratio.py` | The `make comment-ratio` gate: `#` lines ≤ 15% of non-blank lines per file, docstrings excluded, `src/frankstate` report-only |

## Commands (the Makefile is the single interface)

```bash
make help                      # every target
make install-dev | install-mcp # the quality env (examples + databricks) or the mcp env (examples + mcp)
make ci                        # everything the quality job runs, in CI order — run before pushing
make spec-check                # local OpenSpec validation for SDK contracts
make type test-mcp             # in the mcp env: what the mcp job runs
make lint | format | format-check | type | test | test-frankstate | cov | cov-frankstate
make comment-ratio | yaml-check | audit | pre-commit | build
make release-prepare VERSION=x # what semantic-release calls; never by hand
```

`ci.yaml` and `release.yaml` call these same targets, so they cannot drift.

## Guardrails (DO NOT)

- Do not edit `CHANGELOG.md` or bump the version; change the commit message instead.
- Do not commit or push without the maintainer's explicit request.
- Do not create `.yml` files — always `.yaml` (`make yaml-check`).
- Do not hardcode endpoints, model names or credentials; `config_llms.yaml` declares
  kwargs and `{secret: NAME}` names, values live in env, `.env` or Key Vault.
- Do not import `core_ai_examples.utils.secrets` outside `core_ai_examples/config/settings.py`, and do not read a secret
  past settings; two readers of one value is how they diverge.
- Do not import `core_ai_examples` or its subpackages from `src/frankstate`.
- Do not construct a provider class (`ChatOllama`, `ChatDatabricks`, …) in application
  code; `LLMServices.launch().require(...)` is the only path.
- Do not exceed 15% comment lines in a new or changed file (`make comment-ratio`).
- Do not add a named LangGraph option to `WorkflowBuilder` or a node; forward it as `**kwargs`.
- Do not sync `--group databricks` and `--group mcp` together, and do not put a provider
  the `mcp` env lacks under `launch` in the shipped yaml.
- Do not add `continue-on-error` to a CI job; a gate that cannot fail is not a gate.
- Do not write a `verified` entry in a docs page on someone else's behalf.
- Do not delete a comment that is the only record of a real failure.

## What changes together

| If you change… | Also update… |
| --- | --- |
| The `src/frankstate` public surface | affected OpenSpec contracts, tests and doubles, `README-pypi.md`, `docs/architecture.md`; state it in the PR body |
| `llm_services.py` | the `channel-planning` homologue, `config_llms.yaml`, `tests/unit_test/examples/services/test_llm_services.py`, `docs/llm-services.md` |
| `config_llms.yaml` | `tests/unit_test/examples/config/test_config_llms_yaml.py` builds every launch key; `.env.example` if a secret name is new |
| `core_ai_examples/config/settings.py` | `tests/unit_test/examples/config/test_core_settings.py`, `.env.example`, `tests/unit_test/examples/conftest.py`'s managed env list |
| `pyproject.toml` dependencies | `uv.lock` (`uv lock`); the ranges in `docs/architecture.md`; a group also means `Makefile` `install-*`, both syncs in `ci.yaml`, Dockerfiles, Azure pipelines and the groups table in `docs/examples.md` |
| A tool's `*Property.name` | the lists in `config_nodes.yaml`, `SKILL.md`, `test_pokemon_tools.py` |
| A layout's runtime needs | its `require(...)` call and `docs/examples.md`'s table |
| A CI check | the Makefile target and `ci.yaml`, which calls it |
| A required check name | Update the existing `main` ruleset in GitHub Settings and `docs/release.md` |
| `[tool.semantic_release]` release rules | the type table in `docs/ways-of-working.md` and `docs/release.md` |
| A new docs concept | OKF v0.3 frontmatter (`type` + `generated: {by, at}`), `docs/index.md` and the table in `README.md` |

## Example and notebook design

- Prefer `ainvoke`, `astream` and bounded `abatch` for I/O. Use async HTTP
  clients with timeouts and explicit cleanup. Offload blocking PDF and storage
  work with `asyncio.to_thread`. Keep pure calculations and required sync
  entry points such as MLflow `predict` synchronous. Never start a nested event loop.

- Prefer `StateEnhancer` with `SimpleNode` for application state updates,
  `StateEvaluator` for routing and `StateCommander` for combined updates and
  routing. Keep independent calculations pure. Use `NativeNode` for compiled
  subgraphs or integrations that need the original action.

- In `core_ai_examples/components/`, put exactly one concrete handler in each
  action-named module. Inherit directly from `StateEvaluator` in `edges/evaluators/`,
  `StateEnhancer` in `nodes/enhancers/` or `StateCommander` in `nodes/commanders/`.
  Implement `evaluate`, `enhance` or `command` there. Compose reusable handlers
  through injection. Avoid intermediate handler bases, module-level helper
  functions and inline models. Keep handler-only helpers private.
- Put graph input, output and state in `schemas/stategraph/`, individual `Send`
  inputs in `schemas/payloads/`, tool arguments in `schemas/basetools/`, and
  interrupt and structured output contracts in their respective schema packages.
  Keep schemas independent of components. See `docs/ways-of-working.md` and
  `tests/unit_test/examples/config/test_layer_imports.py` for the enforced rules.

- Register every example node in `config_nodes.yaml` with `id`, `name`, `type`
  and `metadata`. For `type: native`, set `metadata.action_kind` to `callable`,
  `runnable` or `subgraph`; identify compiled children by `metadata.layout`.
  Load `CONFIG_NODES` with `load_node_registry()` in `build_runtime()`. Bind
  actions in Python, forward the registered name and metadata in `layout()`,
  and use the resulting node names in edges and `path_map`. This convention
  belongs to the examples; keep frankstate independent of the registry.

- Give each layout one observable LangGraph lesson. Define one direct `GraphLayout`
  subclass named `<Name>Layout` per `*_graph.py`, with `build_runtime()` and `layout()`.
  Keep topology explicit. Reuse state handlers, runnable builders and compiled subgraphs
  across independent layouts. Keep components in role-specific directories with
  action-based names. Keep handler-specific logic in methods on that handler.
  Extract shared, graph-independent domain logic into `utils/` when independent
  components need it. Use Pydantic for runtime contracts. Leave `main.py` empty.
- Name lessons `research/demo_<feature>_<layout_id>.ipynb` (shorten when clear).
  A comparison can share a notebook. Save each graph as Mermaid in
  `artifacts/layouts/<layout_id>.md` and link to it from the lesson.
- Use `research/demo_multimodal_local_rag.ipynb` as a design reference. Start with
  a concrete question and prerequisites. Preserve useful explanatory images as
  Markdown attachments when modernizing a lesson. Show the data flow before the graph.
- Use short, ordered sections. Inspect inputs and intermediate results, exercise
  reusable components individually, then compile with `WorkflowBuilder(layout=...)`
  and run the complete graph asynchronously. Show evidence, state updates and
  bounded failure paths with executable assertions. Explain concepts in Markdown
  and use focused English `# NOTE:` comments for non-obvious implementation choices.
- Support Run All from a fresh kernel with documented prerequisites. Use existing
  utilities to create missing local indexes and reopen persistent stores. For
  multimodal RAG, show the indexed representation and the original evidence.
  Tag external calls and dependent cells `live`; keep deterministic exercises
  independent and isolate cloud-specific lessons from the local workflow.

## Conventions

- Python ≥ 3.12.3, uv project; ruff and strict mypy over the whole tree; two coverage
  gates (`frankstate` ≥ 90% on 3.12/3.13/3.14, the whole tree above an explicit floor).
- One branch, `main`; squash-merge; the PR title is the commit and is validated in CI.
- All code, comments and docs in English.
