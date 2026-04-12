# ARX-RESEARCH

**Autonomous Research Exploration and Invention Tool**

arx-research takes a corpus (papers, code, docs) and runs a self-improving research loop:
builds a knowledge graph, deploys specialized agents to explore/critique/synthesize,
evaluates findings via LLM-as-judge, and produces structured reports with provenance
for every claim.

## Two Modes

**Analyze** — Find non-obvious connections in existing work.
```bash
arx-research run --mode analyze
```

**Invent** — Generate novel hypotheses beyond the corpus, verified computationally.
```bash
arx-research run --mode invent
```

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Set API key
export ANTHROPIC_API_KEY="your-key"

# Initialize a project
cd examples/graphrag-paper
arx-research init
arx-research run --max-cycles 10
arx-research report
arx-research findings
```

## Architecture

```
Corpus → Knowledge Graph → Research Agents → Judge → SQLite Store → Report
                ↑                                         |
                └── findings added back to graph ─────────┘
```

**Research Agents:** Explorer (bold hypotheses), Critic (pressure-test), Synthesizer
(combine findings), Contrarian (argue the opposite), Scoper (adjust research direction).

**Invention Agents:** Inventor (T=1.0), Feasibility Checker (T=0.1), Prior Art Scout,
Verifier (writes + runs test code), Refinement Agent.

**Judge:** Separate LLM model. Structured rubric scoring. Anti-hallucination
checks. Provenance verification.

## CLI Commands

```bash
arx-research init                        # Create project, build DB
arx-research run                         # Start research loop
arx-research run --max-cycles 20         # Fixed cycle count
arx-research run --single                # One cycle
arx-research status                      # Cycle count, best findings
arx-research findings                    # Top findings table
arx-research show <finding_id>           # Full detail view
arx-research dead-ends                   # Discarded findings
arx-research lessons                     # Self-improvement rules
arx-research report                      # Generate RESEARCH_REPORT.md
arx-research report --format html        # Interactive HTML report
arx-research report --diff               # Changes since last report
arx-research export --format json        # Machine-readable export
arx-research reset                       # Delete research state
```

## Configuration

Create `arx-research.toml` in your project root:

```toml
[project]
name = "my-research"
corpus_dir = "./corpus"

[research]
mode = "analyze"          # or "invent"
max_cycles = 20

[llm]
provider = "anthropic"
model = "claude-opus-4-5"
api_key_env = "ANTHROPIC_API_KEY"

[judge]
provider = "anthropic"
model = "claude-sonnet-4-20250514"
```

See `examples/` for complete configurations.

## Anti-Hallucination Guarantees

1. **Provenance is structural** — every finding cites graph node IDs verified by
   dictionary lookup (no LLM judgment).
2. **Judge sees source content** — evaluates the finding against actual cited node
   content, not just the claim.
3. **Agent ≠ judge** — different model instances prevent self-rubber-stamping.
4. **Dead end memory** — discarded patterns surfaced to all future agents.
5. **Confidence tiers** — report separates high-confidence (≥0.85) from speculative.

## IP Protection (Invent Mode)

- AES-256-GCM encryption at rest for invention records
- SHA-256 hash log with timestamps for prior art dating
- Consumer endpoint blocking (API-only)
- No telemetry, no cloud sync
- Optional clipboard disable in HTML reports

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Requirements

- Python 3.11+
- `click`, `rich`, `anthropic`, `openai`, `networkx`, `cryptography`
- Optional: `graphifyy` (knowledge graph), `faster-whisper` (video)

## License

MIT
