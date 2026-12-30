# StateEnhancer

## Purpose

Compute a partial state update from the input a step needs.

## Requirements

### Requirement: Native results

`StateEnhancer.enhance(state, ...)` SHALL support synchronous and asynchronous dictionary updates (including `TypedDict`), `Command` and `None` for structured state.

#### Scenario: Apply a result

- **WHEN** an enhancer returns an update, a command or no value
- **THEN** LangGraph receives the result unchanged and applies its own update and reducer rules.

#### Scenario: Mapping validation

- **WHEN** an enhancer returns `UserDict` in `test_mapping_validation`
- **THEN** the graph propagates LangGraph's native validation result without converting the mapping.
