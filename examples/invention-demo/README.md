# Invention Mode Demo

This example runs arx-research in **invent** mode on 3 papers about attention
mechanisms, efficient transformers, and locality-sensitive hashing.

## Setup

```bash
export ANTHROPIC_API_KEY="your-key-here"
cd examples/invention-demo
arx-research init
arx-research run --max-cycles 10
arx-research report
```

## What to Expect

The system builds a knowledge graph, identifies gaps (e.g., missing efficient
attention methods), then generates novel hypotheses at temperature 1.0.
Each invention goes through feasibility checking, prior art search,
computational verification, and judge evaluation.

Output:
- `research/findings.db` — All findings with verification results
- `research/graph.json` — Knowledge graph
- `research/PAPER_SCAFFOLD.md` — Draft paper structure

Note: the `[ip_protection]` settings in this config are parsed and validated,
but the encryption and SHA-256 hash-log components in `arx_research/ip/` are
not yet called by `arx-research run`, so no `invention_hashes.log` is written.
