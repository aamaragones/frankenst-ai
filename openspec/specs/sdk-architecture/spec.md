# SDK architecture

## Purpose

Keep workflow assembly independent of application code.

## Requirements

### Requirement: Dependency boundaries

The SDK SHALL depend only on its own modules, Python and declared runtime dependencies.

#### Scenario: Standalone installation

- **WHEN** a consumer installs the wheel with `uv add frankstate`
- **THEN** the only application package in the wheel is `frankstate`, usable without example providers or configuration.

#### Scenario: Layout composition

- **WHEN** a layout combines reusable handlers and native actions
- **THEN** entities describe the graph, managers prepare registrations and `WorkflowBuilder` applies them to the caller's graph.
