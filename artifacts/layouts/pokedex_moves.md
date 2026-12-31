# pokedex_moves

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	normalize(normalize)
	lookup(lookup)
	list_moves(list_moves)
	__end__([<p>__end__</p>]):::last
	__start__ --> normalize;
	lookup --> list_moves;
	normalize --> lookup;
	list_moves --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
