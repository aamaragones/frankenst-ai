# StateEvaluator

## Purpose

Reuse routing decisions across graphs with different node names.

## Requirements

### Requirement: Routing decisions

`StateEvaluator.evaluate(state, ...)` SHALL support sync or async decisions, multiple destinations and native `Send` dispatch.

#### Scenario: Semantic key

- **WHEN** two layouts map the same decision to different targets
- **THEN** each layout follows its own `path_map` with the same evaluator logic.

#### Scenario: Fan-out

- **WHEN** the evaluator returns several `Send` objects targeting one worker
- **THEN** each worker invocation receives its own payload.
