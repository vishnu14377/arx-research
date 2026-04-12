# GraphRAG: Graph-Based Retrieval Augmented Generation

## Abstract

This paper introduces GraphRAG, a method that uses knowledge graphs to enhance
retrieval-augmented generation. Traditional RAG systems retrieve individual chunks
of text, losing cross-document relationships. GraphRAG builds a graph of entities
and relationships, then uses community detection to create hierarchical summaries.

## Key Claims

1. Community summaries provide better global answers than individual chunk retrieval.
2. Leiden community detection produces stable, hierarchical clusters of related entities.
3. The graph construction step is the most expensive part of the pipeline.

## Methods

- Entity extraction via LLM
- Relationship extraction via LLM
- Leiden community detection for clustering
- Community summary generation at multiple hierarchy levels
