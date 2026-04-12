# GraphRAG Analysis Example

This example runs arx-research in **analyze** mode on a summary of the GraphRAG paper.

## Setup

```bash
export ANTHROPIC_API_KEY="your-key-here"
cd examples/graphrag-paper
arx-research init
arx-research run --max-cycles 10
arx-research report
arx-research findings
```

## What to Expect

The system will build a knowledge graph from the corpus, then run 10 research
cycles with different agents (explorer, critic, synthesizer, contrarian, scoper).
Each cycle produces a finding that is evaluated by the judge.

Output:
- `research/findings.db` — SQLite database with all findings
- `research/graph.json` — Knowledge graph
- `research/RESEARCH_REPORT.md` — Structured report
