# BaseNode

## Purpose

Give all node declarations the same registration contract.

## Requirements

### Requirement: Action and options

`BaseNode` subclasses SHALL expose a name and a read-only `action` returning the original callable or runnable.

#### Scenario: Missing action

- **WHEN** a subclass omits the abstract property
- **THEN** instantiation raises `TypeError`.

#### Scenario: Invalid option

- **WHEN** an option is unknown to the installed `add_node()` signature or overrides `node` or `action`
- **THEN** declaration raises `TypeError`; later invalid mutations fail before the first registration.
