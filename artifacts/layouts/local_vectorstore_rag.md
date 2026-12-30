# local_vectorstore_rag

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	NoEvidence(NoEvidence)
	GenerationNode(GenerationNode)
	RetrieverNode(RetrieverNode)
	RewriteNode(RewriteNode)
	__end__([<p>__end__</p>]):::last
	RetrieverNode -. &nbsp;generate&nbsp; .-> GenerationNode;
	RetrieverNode -. &nbsp;no_evidence&nbsp; .-> NoEvidence;
	RetrieverNode -. &nbsp;rewrite&nbsp; .-> RewriteNode;
	RewriteNode --> RetrieverNode;
	__start__ --> RetrieverNode;
	GenerationNode --> __end__;
	NoEvidence --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
