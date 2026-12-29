# StateEnhancer

## Purpose

Compute a partial state update from the input a step needs.

## Requirements

### Requirement: Native results

`StateEnhancer.enhance(state, ...)` SHALL support synchronous and asynchronous results: a mapping, `Command` or `None`.

#### Scenario: Apply a result

- **WHEN** an enhancer returns an update, a command or no value
- **THEN** LangGraph receives the result unchanged and applies its own update and reducer rules.
