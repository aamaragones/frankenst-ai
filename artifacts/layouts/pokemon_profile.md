# pokemon_profile

`assemble` runs once, after both `types` and `evolution` finish. The two incoming arrows represent a single join.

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
	types(types)
	format(format)
	evolution(evolution)
	assemble(assemble)
	__end__([<p>__end__</p>]):::last
	__start__ --> normalize;
	evolution --> assemble;
	format --> evolution;
	lookup --> format;
	lookup --> types;
	normalize --> lookup;
	types --> assemble;
	assemble --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
