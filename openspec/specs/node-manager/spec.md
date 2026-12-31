# NodeManager

## Purpose

Prepare ordered `add_node()` calls from named declarations.

## Requirements

### Requirement: Unique registrations

`NodeManager` SHALL accept individual nodes or iterables and preserve insertion order, original actions and validated options. Direct declarations precede sequence-only nodes.

#### Scenario: Shared sequence member

- **WHEN** overlapping sequences reference the same node instance
- **THEN** `add_references()` reuses its registration.

#### Scenario: Duplicate name

- **WHEN** direct declarations repeat a name or a sequence references another instance with that name
- **THEN** assembly raises `ValueError` before mutating the graph.

#### Scenario: Removal

- **WHEN** `remove_node()` receives a name or node
- **THEN** it removes the matching name or raises `ValueError` if absent.
