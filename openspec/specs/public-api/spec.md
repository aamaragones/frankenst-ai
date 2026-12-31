# Public API

## Purpose

Define imports and compatibility for SDK consumers.

## Requirements

### Requirement: Stable entry point

`frankstate` SHALL export only `WorkflowBuilder` at its root.

#### Scenario: Import a contract

- **WHEN** a consumer needs an entity or manager
- **THEN** its concrete module provides it and the intermediate packages expose no shortcuts.

### Requirement: Supported environments

The package SHALL support Python `>=3.12.3` and LangGraph `>=1.3,<2` within its declared dependency ranges.

#### Scenario: Dependency floors

- **WHEN** the installed wheel runs against the minimum compatible dependencies
- **THEN** the SDK suite passes with version-specific cases limited to available native features.
