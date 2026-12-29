# CommandNode

## Purpose

Describe diagram targets independently of the command executed at runtime.

## Requirements

### Requirement: Explicit routes

`CommandNode` SHALL require at least one route across the commander's local and parent dictionaries, with non-blank string keys and targets.

#### Scenario: Empty or malformed maps

- **WHEN** both maps are empty or either is malformed
- **THEN** construction raises `ValueError`.

#### Scenario: Mixed scopes

- **WHEN** local and parent routes coexist
- **THEN** construction snapshots unique local targets in declaration order and exposes `commander.command` unchanged.

#### Scenario: Parent only

- **WHEN** every route targets the immediate parent
- **THEN** registration supplies `destinations=()` to suppress local inference.

#### Scenario: Diagram labels

- **WHEN** explicit `destinations` differ from the local target set or use anything other than a target tuple or a target-to-nonblank-label dictionary
- **THEN** registration preparation raises `ValueError`.
