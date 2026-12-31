# RunnableBuilder

## Purpose

Build and reuse an LCEL runnable with optional chat capabilities.

## Requirements

### Requirement: Lazy composition

`RunnableBuilder` SHALL cache the result of `_configure_runnable()` per instance and expose it through `get()` and `runnable`.

#### Scenario: Invocation and streaming

- **WHEN** callers use `invoke`, `ainvoke`, `stream` or `astream`
- **THEN** the same runnable receives the input and options, including `config`.

### Requirement: Optional chat model

`model` SHALL return the supplied chat model and raise `ValueError` only on access if absent.

#### Scenario: Retrieval without chat

- **WHEN** a builder configures retrieval, embeddings or a transformation without reading `model`
- **THEN** it runs without a chat dependency.
