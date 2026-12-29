# EdgeManager

## Purpose

Prepare separate static and conditional registration calls.

## Requirements

### Requirement: Ordered connections

`EdgeManager` SHALL expand sequences in place and preserve order, duplicates and options within each registration group.

#### Scenario: Mixed edges

- **WHEN** a layout interleaves static edges, sequences and branches
- **THEN** static calls contain endpoint pairs and conditional calls contain source, original path and `path_map`.

#### Scenario: Native validation

- **WHEN** edge options are unsupported or branch names collide at one source
- **THEN** LangGraph's registration error reaches the caller.

#### Scenario: Filtered lookup

- **WHEN** `get_edges()` receives a filter
- **THEN** it returns exact class matches for static or conditional edge types and raises `TypeError` for invalid filters.
