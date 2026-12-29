# ConditionalEdge

## Purpose

Connect a decision to graph-specific destinations.

## Requirements

### Requirement: Original path

`ConditionalEdge` SHALL expose `StateEvaluator.evaluate` or the original routing callable and preserve the optional `path_map`.

#### Scenario: Independent branches

- **WHEN** distinct sync and async paths share a source
- **THEN** each keeps its name, signature, return annotations and mapping.

#### Scenario: Invalid path

- **WHEN** the resolved path is not callable
- **THEN** construction raises `TypeError`.
