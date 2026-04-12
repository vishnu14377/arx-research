# GraphRAG: Graph-Based Retrieval Augmented Generation

## Overview

GraphRAG is a structured approach to retrieval-augmented generation that builds a
knowledge graph from source documents before answering queries. Unlike standard RAG
which retrieves individual text chunks, GraphRAG leverages the graph structure to
answer global queries that span multiple documents.

## Key Concepts

1. Entity and relationship extraction from source documents using an LLM.
2. Leiden community detection to cluster related entities hierarchically.
3. Community summary generation at multiple levels of the hierarchy.
4. Query routing: local search for specific entities, global search via community summaries.

## Architecture

- **Indexing pipeline**: Documents → entity extraction → relationship extraction → graph construction → community detection → summary generation.
- **Query pipeline**: Query → classify (local vs global) → retrieve relevant subgraph or community summaries → generate answer with citations.

## Strengths

- Handles global queries ("What are the main themes?") that standard RAG fails on.
- Community summaries provide compressed, high-level views of document clusters.
- Graph structure preserves cross-document relationships lost by chunking.

## Limitations

- Graph construction is expensive (many LLM calls per document).
- Leiden community detection assumes undirected relationships.
- Community summaries may lose fine-grained details.
- No incremental update mechanism — requires full rebuild on corpus changes.
