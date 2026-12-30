# simple_oak

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	OakLangAgent(OakLangAgent)
	OakTools(OakTools)
	__end__([<p>__end__</p>]):::last
	OakLangAgent -. &nbsp;tools&nbsp; .-> OakTools;
	OakLangAgent -. &nbsp;end&nbsp; .-> __end__;
	OakTools --> OakLangAgent;
	__start__ --> OakLangAgent;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
