# PromptMixin

## Purpose

Provide a prompt hook for chat and retrieval chains.

## Requirements

### Requirement: Prompt construction

`PromptMixin` SHALL require `_build_prompt(**kwargs)` returning a `ChatPromptTemplate` and allow composition with `RunnableBuilder` and `RetrieverMixin`.

#### Scenario: Missing hook

- **WHEN** a concrete builder implements `_configure_runnable()` but omits `_build_prompt()`
- **THEN** instantiation raises `TypeError`.
