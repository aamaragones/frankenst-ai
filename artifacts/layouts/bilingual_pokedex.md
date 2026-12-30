# bilingual_pokedex

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	species_lookup(species_lookup)
	localize(localize)
	__end__([<p>__end__</p>]):::last
	__start__ --> species_lookup;
	species_lookup --> localize;
	localize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
