# SimpleEdge

## Purpose

Declare static transitions, including entry, exit and joins.

## Requirements

### Requirement: Preserve endpoints

`SimpleEdge` SHALL pass a single source or a source list and one target to `add_edge()` with the supplied options.

#### Scenario: Join

- **WHEN** two branches of different depths appear in one source list
- **THEN** the target waits for both branches.
