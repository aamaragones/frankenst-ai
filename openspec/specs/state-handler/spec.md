# Shared handler contracts

## Purpose

Reuse handlers across layouts with different state schemas.

## Requirements

### Requirement: Explicit input checks

Enhancers, evaluators and commanders SHALL accept positional `state` and support inherited `required_state_keys` and explicit `validate_state_keys(available_keys)`.

#### Scenario: Known input

- **WHEN** a caller validates keys missing a required name
- **THEN** validation raises `ValueError` identifying the missing name.

#### Scenario: Dynamic input

- **WHEN** a handler receives a private channel or a `Send` payload
- **THEN** assembly does not infer its required keys from the graph schema.

### Requirement: Dependency injection

Enhancers and evaluators SHALL accept an optional `runnable_builder` and class-annotated options, including inherited names. Mandatory dependencies belong in explicit constructors.

#### Scenario: Invalid injection

- **WHEN** an option is undeclared or overrides a reserved handler member
- **THEN** construction raises `TypeError` before building the runnable.

#### Scenario: Configured handler

- **WHEN** valid options and a builder are supplied
- **THEN** the handler exposes the option values as attributes and `builder.get()` as `runnable`.
