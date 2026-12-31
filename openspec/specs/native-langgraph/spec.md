# Native LangGraph

## Purpose

Keep the execution semantics of direct `StateGraph` registration.

## Requirements

### Requirement: Native execution

The SDK SHALL preserve action signatures, schemas and the compiled graph's native API.

#### Scenario: Injected inputs

- **WHEN** an action requests `config` or `runtime` alongside state
- **THEN** LangGraph supplies those arguments and applies the caller's input, context and output schemas.

#### Scenario: Resume a checkpoint

- **WHEN** a run with a checkpointer pauses and receives `Command(resume=...)` on the same thread
- **THEN** LangGraph resumes the run with its saved state and exposes native history and streaming.

### Requirement: Native options

Declarations SHALL forward native options through `**kwargs` and leave execution policies to LangGraph.

#### Scenario: Node policy

- **WHEN** a node overrides a graph retry default
- **THEN** the same policy applies as with direct `add_node()` registration.
