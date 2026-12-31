# pokedex_lookup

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
	format(format)
	__end__([<p>__end__</p>]):::last
	__start__ --> normalize;
	lookup --> format;
	normalize --> lookup;
	format --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
