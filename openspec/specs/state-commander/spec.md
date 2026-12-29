# StateCommander

## Purpose

Combine state updates and routing in a native command.

## Requirements

### Requirement: Scoped commands

`StateCommander.command(state, ...)` SHALL return a native `Command` synchronously or asynchronously. `destinations` and `parent_destinations` SHALL default independently to empty dictionaries.

#### Scenario: Local routing

- **WHEN** a command supplies `update` and `goto`
- **THEN** LangGraph applies the update and follows `goto` independently of diagram labels.

#### Scenario: Parallel work in the parent

- **WHEN** a child sends three payloads via `Command.PARENT` to an immediate parent worker with a common successor
- **THEN** the worker runs three times and the successor receives the reduced results once.
