# oak_router

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	EvolutionLookup(EvolutionLookup)
	MoveLookup(MoveLookup)
	TrainerHelp(TrainerHelp)
	__end__([<p>__end__</p>]):::last
	__start__ -. &nbsp;evolve&nbsp; .-> EvolutionLookup;
	__start__ -. &nbsp;moves&nbsp; .-> MoveLookup;
	__start__ -. &nbsp;help&nbsp; .-> TrainerHelp;
	EvolutionLookup --> __end__;
	MoveLookup --> __end__;
	TrainerHelp --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
