# WorkflowBuilder

## Purpose

Assemble a layout on the caller's `StateGraph` and expose native compilation.

## Requirements

### Requirement: In-place assembly

`WorkflowBuilder` SHALL accept a `GraphLayout` subclass, instantiate it once and register nodes, static edges and conditional edges in that order.

#### Scenario: Recompile

- **WHEN** the caller compiles twice with different options
- **THEN** `workflow` remains the supplied graph, `compile` is its bound method and both compilations share layout dependencies.

#### Scenario: Registration failure

- **WHEN** LangGraph rejects a registration after earlier calls succeeded
- **THEN** the error propagates and earlier mutations remain; retry requires a fresh graph.

### Requirement: Offline rendering

`to_mermaid(compiled, **kwargs)` SHALL render the supplied compilation without rebuilding and forward graph inspection options.

#### Scenario: Metadata visibility

- **WHEN** a caller renders a graph with interrupts
- **THEN** interrupt markers remain visible and other metadata appears only with `with_metadata=True`.
