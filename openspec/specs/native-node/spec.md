# NativeNode

## Purpose

Reuse existing LangGraph actions in declarative layouts.

## Requirements

### Requirement: Action identity

`NativeNode` SHALL register the supplied callable, runnable or compiled subgraph by identity.

#### Scenario: Child graph

- **WHEN** a parent registers a compiled child with outgoing diagram destinations
- **THEN** `get_subgraphs()` discovers the child and the parent retains the declared connections.

#### Scenario: Mixed sequence

- **WHEN** a sequence combines a native function, a runnable and a handler
- **THEN** execution order and state match direct registration.
