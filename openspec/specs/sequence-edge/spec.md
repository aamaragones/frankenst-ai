# SequenceEdge

## Purpose

Connect adjacent nodes in a fixed sequence of graph declarations.

## Requirements

### Requirement: Pairwise expansion

`SequenceEdge` SHALL snapshot an ordered sequence of at least two `BaseNode` instances with distinct names.

#### Scenario: Static successors

- **WHEN** the original list changes after declaration
- **THEN** expansion still connects each original adjacent pair, even when a step also routes dynamically.

#### Scenario: Invalid sequence

- **WHEN** the input is unordered, contains non-nodes, repeats names or has fewer than two nodes
- **THEN** construction rejects it before graph registration.
