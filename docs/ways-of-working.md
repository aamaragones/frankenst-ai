---
type: Guide
title: Ways of Working
description: Layers and what may import what, the Makefile as the single interface, Conventional Commits and what each type releases, the PR standard, the OKF documentation rule and the comment-ratio rule.
tags: [ways-of-working, conventional-commits, pull-requests, ci, documentation]
generated:
    by: OpenCode/gpt-6.3-astra
    at: "2026-12-29T19:11:28Z"
---

# Ways of Working

## Layers

`src/frankstate/` is the published package and the only public API.
`src/core_ai_examples/` contains the reference application, including configuration,
schemas, services and utilities. Its code may change without a release. The dependency rule and the
one sanctioned exception are in [architecture.md](architecture.md), and a test
enforces them. Choose a type that describes the change. Only commits that affect
the distribution participate in version selection.

## Developing reference examples

These conventions apply to `core_ai_examples`. See [architecture.md](architecture.md#layers-and-the-dependency-rule)
for dependency boundaries and [examples.md](examples.md) for running the demos.

1. **Start with one observable behavior.** Name the LangGraph feature, the
   question the lesson answers and the expected result in the examples table.
   Keep provider variations together when they teach the same behavior.
2. **Use one layout per module.** In `config/graph_layout/<name>_graph.py`,
   subclass `GraphLayout` directly and name the class `<Name>Layout`, as in
   `WorkflowBuilder(layout=SimpleOakLayout, workflow=workflow)`.
   Resolve dependencies in `build_runtime()`
   and declare every node and edge in `layout()`. Keep the topology readable
   in one place. Avoid layout inheritance and helper methods such as
   `result_node()` that hide part of the graph.
3. **Reuse behavior across graphs.** Check existing handlers, tools, runnables
   and compiled subgraphs first. Give each handler the smallest state input it
   needs and return partial updates. For example, the
   [evolution](../src/core_ai_examples/config/graph_layout/pokedex_lookup_graph.py)
   and [moves](../src/core_ai_examples/config/graph_layout/pokedex_moves_graph.py)
   layouts share `NormalizeSpeciesName` and `LookupSpecies` and declare separate
   output nodes. Test the common updates and each public result.
4. **Name modules by action.** Use `snake_case` and one concrete handler per
   module. Follow the [handler and schema boundaries](#handler-and-schema-boundaries)
   below. Use `# NOTE:` sparingly to explain a non-obvious choice or a reuse boundary.
5. **Validate payloads with Pydantic.** Declare constraints once in the owning
   schema. Pass it to native tool, structured output and interrupt APIs. At
   boundaries without automatic validation, use `model_validate` or `TypeAdapter`.
   Keep ad hoc payload checks out of layouts, handlers and notebooks. Assert
   observable results and verify that rejected requests cause no side effects.
6. **Keep the core lesson reproducible.** Prefer `ainvoke` and `astream` for
   graph execution and await I/O. Keep pure transformations synchronous.
   Run tests offline with deterministic inputs and doubles. Isolate live
   Ollama, Azure, Databricks and MCP integrations in their documented profiles.
7. **Publish an executable walkthrough.** Use
   `research/demo_<feature>_<layout_id>.ipynb` per primary layout. Shorten
   repetitive names when the scope is clear: `demo_multimodal_local_rag.ipynb`
   covers `local_vectorstore_rag` and keeps Azure in its own kernel. A comparison
   variant can share its lesson. Run from a fresh kernel and assert both a
   successful result and a boundary case. Call `save_layout_diagram` for each
   compiled graph to refresh `artifacts/layouts/<layout_id>.md`. Link the
   notebook and diagrams from the examples guide.

Review file placement with `tests/unit_test/examples/config/test_layer_imports.py`.

### Handler and schema boundaries

These conventions apply to `src/core_ai_examples/`. They guide how the examples
use the SDK without restricting what consumers can pass to LangGraph.

| Action | Module under `components/` | Direct base and method | Layout declaration |
| --- | --- | --- | --- |
| Return a partial update | `nodes/enhancers/` | `StateEnhancer.enhance` | `SimpleNode` |
| Select a route or dispatch workers | `edges/evaluators/` | `StateEvaluator.evaluate` | `ConditionalEdge` |
| Update state and choose a destination together | `nodes/commanders/` | `StateCommander.command` | `CommandNode` |

Implement the method on the concrete class. Keep helpers used only by the
handler private on that class. Compose handlers through explicit dependencies:
`ScoreMatchup(inspector=InspectMember())` reuses Team Scout's lookup. Both
`DispatchTeam` and `DispatchMatchups` directly implement `StateEvaluator` so
each input annotation describes exactly what LangGraph should supply. A short
`Send` comprehension can appear in both. Keep independent calculations such
as `matchup_points` in `utils/` and runnable construction in `components/runnables/`.
Use `NativeNode` when the original action matters, as with Oak Router's compiled
children. Keep native options such as `input_schema` on the node declaration.

Choose a schema by the boundary where data is consumed:

| Directory under `schemas/` | Contract |
| --- | --- |
| `stategraph/` | Graph input, state channels, output projections and routing keys |
| `payloads/` | Pydantic inputs to individual `Send` tasks, such as `Inspection` and `Matchup` |
| `basetools/` | Tool arguments exposed through `args_schema` |
| `interrupt/` | Pause requests and resume decisions |
| `structured_output/` | Model response schemas |
| `custom_input/` | Served agent startup parameters outside the conversation, such as `PokedexCustomInput.language` |
| `responses/` | HTTP message envelopes accepted by local Responses handlers |

For example, `GymRequest` describes the whole roster, `Matchup` carries one
slot and its gym, and `Score` describes one row of the shared `scores` channel.
`Matchup` extends the immutable `Inspection` data contract. The direct inheritance
rule above applies to handlers. Schemas can share fields through inheritance and
must remain independent of components, layouts and services.

These rules guide the reference application. Use [SDK specifications](#sdk-specifications)
when a change affects the behavior published to SDK consumers.

### Async examples

Await graph calls with `ainvoke` and inspect updates with `astream`. Bound
`abatch` concurrency for model calls. Keep HTTP clients open through the last
await and close them on failure too. Offload blocking filesystem access, PDF
partitioning and synchronous SDK calls with `asyncio.to_thread` when running
inside an event loop. Pure calculations can stay synchronous. MLflow `predict`
and the Azure Functions using synchronous Search and Blob clients run in
synchronous workers. Avoid wrapping a blocking call in an `async def` alone.

## The Makefile is the single interface

Install `uv`, GNU Make and `actionlint` 1.7.9. `make help` lists the local targets.

```bash
make install-dev     # local examples and quality checks
make install-azure test-azure              # separate .venv-azure
make install-databricks test-databricks    # separate .venv-databricks
make ci              # workflow checks, release tests, quality, coverage, audit and build
make install-mcp     # add MCP to the local examples environment
make type test-mcp   # what the mcp job runs there
make test-frankstate # the published slice only
make hooks           # install pre-commit; make pre-commit runs every hook over the tree
```

| Gate | What it prevents |
| --- | --- |
| `lint`, `format-check` | ruff over the whole tree; the examples used to be tab-indented because the formatter only saw `frankstate` |
| `type` | strict mypy over `src`, `tests/support`, `.github/scripts`, `main.py` |
| `cov-frankstate` | the wheel's suite under 90% on Python 3.12, 3.13 and 3.14; this is the release gate |
| `compatibility` | the installed package fails tests on Python 3.13 with minimum or latest compatible dependencies, independently of the example groups |
| `cov` | the whole tree above an explicit floor, ratcheted upward; a lower number beats hiding the untested Functions code with `omit` |
| `test-mcp` | in the `mcp` env: the import probe fails when the group is missing, then the whole suite runs without `databricks-langchain`, MCP server tests included |
| `comment-ratio` | `#` comment lines above 15% of a file's non-blank lines (docstrings do not count); `src/frankstate` is reported, not failed |
| `yaml-check` | any `.yml`: the house extension is `.yaml` |
| `audit` | `pip-audit` over the locked runtime deps; an accepted advisory is listed in the Makefile with its reason |
| `pre-commit` | hygiene hooks over everything, not only the published slice |

GitHub Actions also runs Gitleaks and Dependency Review on pull requests.

Dependabot groups weekly minor and patch updates into one PR per ecosystem
(`github-actions` and `uv`). Major versions get individual PRs. Security updates
are independent of these weekly groups. Review the dependency diff and CI results
before merging, especially when several packages share `uv.lock`.

## SDK specifications

[OpenSpec](../openspec/specs/) describes the SDK's current behavior. Start with
[the consumer README](../README-pypi.md), then check the relevant contracts,
implementation and tests. Keep example applications outside this scope.

For changes to SDK behavior, use the [OpenSpec CLI](https://github.com/Fission-AI/OpenSpec)
(tested with 2.5.0) from the repository root:

1. Run `openspec new change <name>` and describe the affected requirements in
   `openspec/changes/<name>/`. Keep scenarios short and identify their tests.
2. Run `make spec-check` for structure and `make test-frankstate` for behavior.
   Resolve discrepancies before changing a public contract.
3. After acceptance, run `openspec archive <name>` and repeat `make spec-check`.

The CLI is a local contributor tool. Installing the wheel and running `make ci`
require no OpenSpec installation.

## Conventional Commits

The PR title becomes the squash commit. `Validate title` checks the format.
Python Semantic Release reads only commits affecting the distribution.

| Type | Release | Use for |
| --- | --- | --- |
| `feat` | minor | a new capability in `src/frankstate` |
| `fix`, `perf`, `revert` | patch | a defect, a revert or a dependency range a consumer resolves |
| `docs`, `refactor`, `test`, `style` | none | documentation, internal restructuring, tests and formatting |
| `<type>!` or `BREAKING CHANGE:` | minor while 0.x | a contract change; becomes major when the API is declared stable |
| `chore`, `build`, `ci` | none | tooling, reference layers, pins |

Scopes are free-form; prefer the layer names (`frankstate`, `config`, `utils`,
`examples`, `services`, `deps`). A compound title `feat: a | fix: b` is accepted for a
PR that carries two themes; the first type controls the squash commit. Prefer one
change per PR and put `!` on the leading type for a breaking change.

## Pull requests

- One theme per PR; split a refactor from a behaviour change.
- Fill the template (`.github/PULL_REQUEST_TEMPLATE.md`). If the PR touches
  `src/frankstate`, say so in the overview: the type you chose is the version bump.
- `make ci` green before pushing.
- Keep the historical `CHANGELOG.md` unchanged. Versions come from Git tags;
  GitHub Releases carry the notes. Regenerate `uv.lock` with `uv lock`.
- Squash-merge into `main`; there is no other long-lived branch. The release mechanics
  are in [release.md](release.md).

## Comments

Comment lines (`#`) stay at or below 15% of a file's non-blank lines; `make comment-ratio`
measures it. Docstrings are not counted, but they are one sentence that states the claim
and its consequence. A comment that is the only record of a real failure stays.

## Documentation

The [OKF v0.3 bundle](index.md) lives in `docs/`. Preserve the root index's
`okf_version`, title, description and SPDX license. `index.md` and `log.md` are
reserved files. Add each new concept to the index and the repository README.
Follow the [specification](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md):

- Use YAML 1.2 frontmatter and CommonMark with GFM tables. OKF requires `type`.
  This repository also records `title`, `description`, `tags` and `generated`.
  Use `Concept`, `Guide`, `Runbook` or `Reference` for `type`.
- On meaningful edits, set `generated.by` to the actual `producer/version` or
  `human:id` and `generated.at` to a quoted RFC 3339 timestamp. Preserve unknown
  keys and verification history. Prefix project extensions with `x-frankstate-`.
- Only `verified` events at or after `generated.at` count. A current `human:`
  event gives human-reviewed status; other current actors give machine-confirmed
  status. Without a current event the page is unverified. Never record a review
  on another person's behalf.
- Resolve links and path fields relative to their file, or from the bundle root
  for paths beginning with `/`. When moving a concept, keep a `status: deprecated`
  pointer with `superseded_by` at its old path.

`README-pypi.md` stays self-contained because PyPI resolves no relative links.

All code, comments and docs in English.
