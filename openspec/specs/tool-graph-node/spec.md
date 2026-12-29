# ToolGraphNode

## Purpose

Use LangGraph tools with layout naming conventions.

## Requirements

### Requirement: Tool registration

`ToolGraphNode` SHALL preserve the original `ToolNode` and use the explicit name, the tool node's name or `tools`, in that order.

#### Scenario: Name override

- **WHEN** a layout names a tool node explicitly
- **THEN** registration uses that name and preserves the tool node's tags and execution.

#### Scenario: Missing tool node

- **WHEN** `tool_node` is `None`
- **THEN** construction raises `ValueError`.
