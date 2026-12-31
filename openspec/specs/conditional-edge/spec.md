# ConditionalEdge

## Purpose

Connect a decision to graph-specific destinations.

## Requirements

### Requirement: Original path

`ConditionalEdge` SHALL expose `StateEvaluator.evaluate`, the original callable or the original LangChain `Runnable` and preserve the optional `path_map`.

#### Scenario: Independent branches

- **WHEN** distinct sync and async paths share a source
- **THEN** each keeps its name, signature, return annotations and mapping.

#### Scenario: Runnable path

- **WHEN** a named runnable selects a mapped branch in `test_runnable_router`
- **THEN** registration preserves its identity and routes as direct registration does.

#### Scenario: Invalid path

- **WHEN** the resolved path is neither callable nor a `Runnable`
- **THEN** construction raises `TypeError`.
