# RetrieverMixin

## Purpose

Provide retrieval independently of prompts and chat models.

## Requirements

### Requirement: Lazy resolution

`RetrieverMixin` SHALL resolve and cache `retriever` on first access, preferring an injected retriever over `vectordb`.

#### Scenario: Vector store only

- **WHEN** a builder reads `retriever` repeatedly
- **THEN** the vector store creates one retriever through `as_retriever()` and subsequent reads reuse it.

#### Scenario: Missing source

- **WHEN** neither source exists
- **THEN** reading `retriever` raises `ValueError`.
