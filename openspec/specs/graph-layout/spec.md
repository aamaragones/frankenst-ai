# GraphLayout

## Purpose

Separate dependency construction from graph declaration.

## Requirements

### Requirement: Runtime projection

`GraphLayout` SHALL project `build_runtime()` dependencies before calling `layout()` and reuse the completed layout.

#### Scenario: Inherited dependencies

- **WHEN** a subclass inherits annotations with deferred types
- **THEN** runtime keys must match all layout annotation names, including `ClassVar`, without resolving their types.

#### Scenario: Invalid runtime

- **WHEN** runtime is not a string-keyed dictionary, omits or adds keys, or uses reserved members
- **THEN** assembly fails before `layout()` runs.

### Requirement: Ordered discovery

`layout()` SHALL return `None`. Getters SHALL discover nodes and edges by type in attribute order, including one level of lists or tuples and skipping dictionaries, nested collections and dependency fields.

#### Scenario: Dependency collision

- **WHEN** a dependency is replaced with a declaration or a new declaration enters its list
- **THEN** assembly fails before registration.

#### Scenario: Repeated lookup

- **WHEN** callers request nodes, edges and runnable builders repeatedly
- **THEN** the same instances are reused and an unknown builder name raises `KeyError`.
