# SimpleNode

## Purpose

Bind a state enhancer to a named step in a LangGraph workflow.

## Requirements

### Requirement: Bound enhancer

`SimpleNode` SHALL expose the supplied `StateEnhancer.enhance` method as its action.

#### Scenario: Asynchronous enhancer

- **WHEN** a layout declares an async enhancer with node metadata
- **THEN** `add_node()` receives the bound async method and the supplied metadata.
