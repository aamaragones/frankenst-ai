## Why

LangGraph accepts runnable routers that lack `__call__`. Its structured state
updates also distinguish dictionaries from arbitrary mappings.

## What Changes

- Forward native runnable paths unchanged, including their branch names.
- Clarify valid dictionary updates while preserving typed handler overrides.
- Compare declarative assembly with direct registration in `test_native_parity.py`.

## Capabilities

### Modified Capabilities

- `conditional-edge`: accept runnable paths.
- `state-enhancer`: clarify structured updates and native failures.

## Impact

ConditionalEdge and EdgeManager gain a wider path type. StateEnhancer retains
its static signature. Compilation and execution remain native.
