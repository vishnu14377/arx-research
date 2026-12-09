# arx-research

A command-line research agent that turns a local corpus of papers, notes, and code into a knowledge graph, runs a multi-agent hypothesis loop over it, and scores every finding with an independent LLM judge. In analyze mode, findings that fail a deterministic provenance check are discarded before they reach the judge.

[![CI](https://github.com/vishnu14377/arx-research/actions/workflows/ci.yml/badge.svg)](https://github.com/vishnu14377/arx-research/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/storage-SQLite-003B57?logo=sqlite&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Overview

LLMs are good at proposing connections between documents, but they also cite sources that do not exist and grade their own work generously. arx-research treats the LLM as one component of a controlled loop rather than the final authority. It extracts a typed knowledge graph from the corpus, then runs one cycle at a time: a role-specific agent proposes a single finding that must cite graph node IDs, those IDs are verified with a plain dictionary lookup, and a separate judge backend scores the finding against a weighted rubric. Kept findings are written back into the graph. Discarded ones are recorded as dead ends, and some failure patterns also produce lessons, which later prompts receive. **Analyze** mode looks for non-obvious connections inside the corpus, and **Invent** mode proposes new hypotheses and tries to check them by having an agent write a Python test script that runs in a Docker container when Docker is available, or otherwise as a local subprocess.

## Key features

- **Two research modes.** `analyze` and `invent`, selected by `[research].mode` in `arx-research.toml`. Each mode has its own agent pipeline and rubric.
- **Corpus to knowledge graph.** The built-in `minimal` builder parses Markdown and text files (headings, bold terms, numbered or bulleted claims) and Python files (modules, classes, functions, call edges via `ast`) into a typed NetworkX `DiGraph` and saves it as `graph.json`. With `engine = "graphify"` (the config default), the optional `graphifyy` package is tried first, and the builder falls back to `minimal` if the import fails or the build raises. The graphify adapter is an untested placeholder; `engine = "minimal"` is the tested path and is what both examples use.
- **Community detection.** Uses Leiden from `graspologic` when it is installed and falls back to NetworkX greedy modularity otherwise. The highest-degree "god nodes" and per-community summaries are used to build agent context.
- **Five analysis agents with a fixed schedule.** Explorer (temperature 0.9), Critic (0.3), and Contrarian (0.7) take turns in round-robin order. Synthesizer (0.5) runs every 5th cycle and Scoper (0.4) every 10th; when both are due, Scoper takes the cycle, so with the defaults Synthesizer runs on cycles 5, 15, 25, and so on. Temperatures and intervals are configurable.
- **Role-specific context under a token budget.** Each role gets a different slice of the graph and the finding history (for example, the Critic gets the strongest finding plus its evidence). Context is trimmed to roughly 3,000 tokens.
- **Deterministic provenance check.** Every cited `evidence_nodes` ID is looked up in the graph with no LLM call. In analyze mode, if none of the cited IDs exist, the finding is discarded before it reaches the judge (when `require_provenance = true`). In invent mode the check is recorded and shown to the judge but does not gate the finding (see [Known limitations](#known-limitations)).
- **Independent LLM-as-judge.** The judge runs on its own backend instance at temperature 0.0 and sees the actual content of the cited nodes. The composite score is computed locally from the judge's per-dimension scores, and any composite the judge returns is ignored. A hallucination flag forces a discard, and in analyze mode a failed provenance check sets the evidence score to zero.
- **Keep / park / discard decisions.** KEEP at 0.70 or above and PARK at 0.40 or above by default (both configurable). Everything below is a DISCARD.
- **Memory of failures.** Dead ends and auto-generated lessons (for example, "Agent cited non-existent nodes") are stored in SQLite and fed into later prompts. Lessons go to every role's prompt except the verifier's, and dead ends go to the explorer, synthesizer, scoper, and inventor prompts.
- **Invent-mode pipeline.** Inventor, then a feasibility gate (discard below 0.4), then a keyword-overlap prior-art check against the graph when `prior_art_check = true` (discard at or above 0.8), then a verifier agent that writes a Python script, then execution of that script with PASS/FAIL parsing, and finally the judge.
- **Verification execution.** When Docker is available, generated scripts run in a container (`python:3.11-slim`, `--network=none`, read-only root filesystem, memory cap). Otherwise they run unsandboxed as a local subprocess with only a timeout, inheriting the caller's environment (see [Known limitations](#known-limitations)).
- **Resilient LLM I/O.** Supports Anthropic and OpenAI-compatible async clients behind a small `LLMBackend` interface. Both clients retry rate-limit (429) and overload or server errors with exponential backoff and use a 120 s timeout. Agents and the judge make up to 3 attempts when the model returns malformed JSON, and the JSON parser handles Markdown code fences.
- **SQLite research store.** A single `findings.db` file in WAL mode with foreign keys on, plus an FTS5 full-text index on findings that triggers keep in sync. It holds findings, dead ends, provenance, lessons, verification results, and config snapshots.
- **Reports.** A Markdown research report with confidence tiers (at least 0.85 is high confidence, 0.70 to 0.84 is confirmed, and parked findings at 0.55 or above are speculative), an invent-mode paper scaffold, a self-contained HTML report with search, minimum-score, and status filters, a diff report against the previous snapshot, and a JSON export.
- **IP-protection building blocks** in `arx_research/ip/`: AES-256-GCM encryption with Argon2id key derivation (when `argon2-cffi` is installed) or PBKDF2-SHA256 at 600,000 iterations, an append-only SHA-256 hash log with timestamps, and a guard against consumer chat endpoints. These are unit-tested but not yet called by `arx-research run` (see [Known limitations](#known-limitations)).

## Architecture

```mermaid
flowchart LR
    corpus[("Corpus<br/>.md / .txt / .py")]
    toml["arx-research.toml"]
    cli["CLI<br/>click + rich"]
    oracle["Oracle<br/>research loop"]

    subgraph graphlayer["Knowledge graph"]
        builder["Graph builder<br/>minimal or graphify"]
        context["Context extractor<br/>god nodes, communities"]
        updater["Graph updater<br/>adds KEEP findings"]
        graphjson[("graph.json")]
    end

    subgraph agentlayer["Agents"]
        analyze["Analyze agents<br/>explorer, critic, contrarian,<br/>synthesizer, scoper"]
        invent["Invent agents<br/>inventor, feasibility,<br/>prior art, verifier"]
    end

    subgraph evallayer["Evaluation"]
        prov["Provenance check<br/>deterministic lookup"]
        priorart["Prior-art check<br/>keyword overlap"]
        judge["Judge evaluator<br/>rubric, temperature 0"]
    end

    subgraph verifylayer["Verification"]
        engine["Verification engine"]
        sandbox["Script runner<br/>Docker or host subprocess"]
    end

    llm["LLM backends<br/>Anthropic / OpenAI-compatible"]
    store[("SQLite findings.db<br/>WAL + FTS5")]
    reports["Reports<br/>Markdown, HTML, diff, JSON"]

    toml --> cli
    cli --> oracle
    oracle -->|"if graph.json missing"| builder
    corpus --> builder --> graphjson
    oracle --> context
    graphjson --> context
    oracle --> analyze
    oracle --> invent
    analyze --> llm
    invent --> llm
    judge --> llm
    oracle --> prov
    oracle --> priorart
    oracle --> judge
    oracle --> engine --> sandbox
    oracle --> store
    oracle --> updater --> graphjson
    cli --> reports
    store --> reports
    graphjson --> reports
```

| Component | Responsibility | Key files |
|---|---|---|
| CLI | Parses commands, loads config, creates the agent and judge backends, and renders tables | `arx_research/cli.py` |
| Config | Loads `arx-research.toml` into frozen dataclasses and validates modes, providers, roles, and rubric weights (keys must match the mode and sum to 1.0) | `arx_research/config.py` |
| Oracle | Runs the research state machine: picks the agent, builds context, runs the provenance, judge, and decision steps, writes to the store, updates the graph, and handles SIGINT so the current cycle can finish | `arx_research/oracle.py` |
| Agents | Fill prompt templates, call the LLM, parse JSON into a `Finding`, and track tokens per cycle | `arx_research/agents/`, `arx_research/prompts/*.md` |
| Knowledge graph | Builds the graph from the corpus, detects communities, extracts role-specific context, and writes KEEP findings back | `arx_research/graph/builder.py`, `context.py`, `updater.py` |
| Judge | Deterministic provenance, rubric weights and composite score, LLM evaluation, keyword prior-art check | `arx_research/judge/` |
| LLM backends | Abstract `LLMBackend` with Anthropic and OpenAI-compatible async implementations and retry/backoff | `arx_research/llm/` |
| Verification | Generates verification scripts through the verifier agent, runs them in Docker or a host subprocess, and parses PASS/FAIL lines | `arx_research/verification/` |
| Store | SQLite persistence for findings, dead ends, provenance, lessons, verification results, and config snapshots | `arx_research/db/store.py`, `schema.sql` |
| Output | Research report, paper scaffold, HTML report, diff report, JSON snapshot | `arx_research/output/` |
| IP protection | Encryption, hash log, and endpoint guard (library only, not wired into `run`) | `arx_research/ip/` |

## Research cycle (analyze mode)

One cycle produces exactly one finding.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as CLI
    participant Oracle as Oracle
    participant Graph as Knowledge graph
    participant Agent as Research agent
    participant LLM as Agent LLM
    participant Prov as Provenance check
    participant Judge as Judge LLM
    participant Store as SQLite store

    User->>CLI: arx-research run --max-cycles N
    CLI->>Oracle: run(max_cycles)
    Oracle->>Graph: load graph.json or build it from the corpus
    loop each cycle
        Oracle->>Oracle: select role from schedule
        Oracle->>Store: read KEEP and PARK findings, dead ends, lessons
        Oracle->>Graph: extract role-specific context
        Oracle->>Agent: research(context)
        Agent->>LLM: prompt template plus context
        LLM-->>Agent: JSON claim with evidence node IDs
        Agent-->>Oracle: Finding
        Oracle->>Store: create finding as pending
        Oracle->>Prov: look up each evidence node ID in the graph
        alt no cited node exists and require_provenance is true
            Oracle->>Store: discard, record dead end and lesson
        else at least one valid node
            Oracle->>Judge: finding, cited node content, provenance
            Judge-->>Oracle: dimension scores and hallucination flag
            Oracle->>Oracle: weighted composite, then keep, park or discard
            Oracle->>Store: save scores and status
            opt status is keep
                Oracle->>Graph: add finding node with supports edges and recompute communities
            end
        end
    end
    Oracle-->>User: per-cycle line and run summary
```

### Invent-mode cycle

```mermaid
flowchart TD
    gap["Gap context<br/>god nodes, dead ends, lessons"] --> inv["Inventor agent<br/>temperature 1.0"]
    inv --> feas{"Feasibility score<br/>below 0.4?"}
    feas -->|yes| discard["Discard and record dead end"]
    feas -->|no| pacheck{"prior_art_check enabled<br/>and graph loaded?"}
    pacheck -->|yes| pa{"Keyword-overlap prior art<br/>at or above threshold?"}
    pa -->|yes| discard
    pa -->|no| scout["Prior Art Scout agent<br/>output not used in decision"]
    scout --> tp{"Testable prediction and<br/>verification required?"}
    pacheck -->|no| tp
    tp -->|yes| ver["Verifier agent writes Python script"]
    ver --> sb["Script run<br/>Docker or host subprocess"]
    sb --> res{"Verification result"}
    res -->|fail| discard
    res -->|inconclusive| park["Park for manual review"]
    res -->|"pass or not computable"| judge["Judge evaluation"]
    tp -->|"no prediction, theoretical allowed"| judge
    tp -->|"no prediction, theoretical not allowed"| discard
    tp -->|"prediction present, verification disabled"| judge
    judge --> dec{"Composite score<br/>and hallucination flag"}
    dec -->|keep| keep["Keep and add to graph"]
    dec -->|park| park
    dec -->|discard| discard
```

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ (uses the standard-library `tomllib`) |
| CLI and terminal output | Click, Rich |
| LLM clients | `anthropic` (async Messages API), `openai` (async Chat Completions) |
| Knowledge graph | NetworkX. Optional: `graphifyy` (`graph` extra) and `graspologic` for Leiden, both used only if importable |
| Persistence | SQLite through the standard-library `sqlite3` (WAL, FTS5); graph stored as JSON |
| Cryptography | `cryptography` (AES-GCM, PBKDF2-HMAC-SHA256). Optional: `argon2-cffi` for Argon2id |
| Verification execution | Docker (`python:3.11-slim`) or an unsandboxed local subprocess |
| Testing | pytest, pytest-asyncio |
| CI | GitHub Actions |

## Project structure

```text
arx-research/
├── arx_research/
│   ├── cli.py              # Click entry point (arx-research ...)
│   ├── config.py           # TOML loader and validation
│   ├── oracle.py           # Research loop orchestrator (analyze and invent cycles)
│   ├── agents/             # Agent base class and 10 role subclasses
│   ├── prompts/            # Prompt templates, one per agent role plus the judge
│   ├── graph/              # Graph builder, context extraction, graph updater
│   ├── judge/              # Provenance, rubric, LLM evaluator, prior-art checker
│   ├── llm/                # LLMBackend interface, Anthropic and OpenAI-compatible backends
│   ├── verification/       # Verification engine and sandbox
│   ├── db/                 # SQLite schema and ResearchStore
│   ├── output/             # Markdown, HTML, diff and paper-scaffold report generators
│   └── ip/                 # Encryption, hash log, IP-protection manager
├── examples/
│   ├── graphrag-paper/     # Analyze-mode example with a one-file corpus
│   └── invention-demo/     # Invent-mode example with three short corpus files
├── tests/                  # pytest suite with a mock LLM backend and sample corpus fixtures
├── docs/
│   └── lessons-learned.md  # Engineering notes on parser and judge pitfalls
├── .github/workflows/ci.yml
├── .env.example
└── pyproject.toml
```

## Getting started

### Prerequisites

- Python 3.11 or newer
- An Anthropic API key (default provider) or an OpenAI API key
- Optional: Docker, which the invent-mode verification sandbox uses when it is available

### Install

```bash
git clone https://github.com/vishnu14377/arx-research.git
cd arx-research
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Configure credentials

API keys are read only from environment variables. The CLI does not load `.env` files on its own.

```bash
cp .env.example .env        # fill in the key(s) you need
set -a; source .env; set +a # or: export ANTHROPIC_API_KEY=...
```

### Run the analyze-mode example

```bash
cd examples/graphrag-paper
arx-research init                  # validate config, create ./research and findings.db
arx-research run --max-cycles 10   # build graph.json, then run 10 cycles (calls the LLM API)
arx-research findings              # table of KEEP findings
arx-research report                # writes research/RESEARCH_REPORT.md
```

`init`, `status`, `findings`, `report` (Markdown, `--format html`, `--diff`), and `export` work offline against this example. CI runs `init`, `status`, `report` (Markdown and HTML), and `export` on every push. `run` needs a live API key and network access and is not run in CI.

To try invent mode, use `examples/invention-demo` instead. `report` then writes `research/PAPER_SCAFFOLD.md`. Verification scripts are generated by an LLM and executed, so read the script-execution notes under [Known limitations](#known-limitations) first.

### CLI reference

| Command | Purpose |
|---|---|
| `arx-research init` | Validate config, create the research directory, initialize `findings.db` |
| `arx-research run [--max-cycles N] [--single]` | Run the research loop (Ctrl+C finishes the current cycle and stops) |
| `arx-research status` | Finding counts by status and the top three findings |
| `arx-research findings [--all]` | Table of KEEP findings sorted by composite score |
| `arx-research show <finding_id>` | Full detail for one finding, including evidence nodes and judge reasoning |
| `arx-research dead-ends` | Recently discarded findings and their reasons |
| `arx-research lessons` | Lessons recorded from failed cycles |
| `arx-research report [--format md\|html] [--diff]` | Generate a report in the research directory |
| `arx-research export --format json` | Write `findings.json` |
| `arx-research reset [--yes]` | Delete the research directory |
| `arx-research add`, `corpus`, `communities` | Placeholders that currently print "Not yet implemented." |

The global option `-c/--config PATH` points at a config file other than `./arx-research.toml`.

## Configuration

### Environment variables

| Name | Required | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | When a provider is `anthropic` (the default) | API key for the agent and judge backends. The variable name can be changed with `[llm].api_key_env`, and the judge reads the same variable. |
| `OPENAI_API_KEY` | When a provider is `openai` or `openai_compat` | API key for the OpenAI-compatible backend |

### `arx-research.toml`

Only `[project].name` is required. Everything else has a default in `arx_research/config.py`. See `examples/*/arx-research.toml` and `tests/fixtures/sample_config.toml` for complete files.

| Section | Key settings (defaults) |
|---|---|
| `[project]` | `name` (required), `corpus_dir = "./corpus"` |
| `[research]` | `mode = "analyze"` or `"invent"`, `max_cycles = 20`, `min_composite_score = 0.70`, `park_score_range = [0.40, 0.69]`, `synthesizer_interval = 5`, `scoper_interval = 10`, `require_provenance = true` |
| `[agents]` | `roles` (subset of explorer, critic, synthesizer, contrarian, scoper), per-role temperatures |
| `[llm]` | `provider = "anthropic"` (`anthropic`, `openai`, `openai_compat`), `model = "claude-opus-4-5"`, `api_key_env = "ANTHROPIC_API_KEY"` |
| `[judge]` | `provider`, `model = "claude-sonnet-4-20250514"`, `rubric_weights`, `hallucination_auto_discard = true`, `provenance_required = true` |
| `[graph]` | `engine = "graphify"` or `"minimal"` |
| `[invention]` | `inventor_temperature = 1.0`, `feasibility_temperature = 0.1`, `verifier_temperature = 0.1`, `prior_art_check = true`, `prior_art_similarity_threshold = 0.8`, `require_computational_verification = true`, `verification_timeout_seconds = 60`, `verification_memory_mb = 2048`, `allow_theoretical_unverified = true` |
| `[output]` | `report_dir = "./research"` |

Default rubric weights:

| Mode | Weights |
|---|---|
| analyze | novelty 0.30, evidence 0.25, significance 0.25, clarity 0.10, surprise 0.10 |
| invent | novelty 0.25, feasibility 0.20, verification 0.25, significance 0.20, publishability 0.10 |

## Testing

```bash
source .venv/bin/activate
python -m pytest -q
```

The pytest suite covers config validation, the SQLite store, graph building and context extraction, provenance, rubric math, the judge, both oracle cycle types, the sandbox and verifier, encryption and the hash log, report generation, and end-to-end runs on a sample corpus. All LLM calls go through an in-test `MockBackend`, so no API key or network access is needed. The sandbox tests start the interpreter found as `python` on `PATH` and need NumPy, so run them inside the activated virtualenv (`numpy` is included in the `dev` extra).

**CI.** `.github/workflows/ci.yml` runs on pushes to `main` and on pull requests for Python 3.11 and 3.12. It installs the package with the `dev` extra, byte-compiles the sources, runs the test suite, and runs an offline CLI smoke test (`init`, `status`, `report`, `report --format html`, `export`) on the bundled analyze example. It does not call any LLM API.

## Design decisions

- **Provenance is a lookup, not a judgment.** Checking cited node IDs against the graph is cheap and deterministic, and it turns invented citations into a hard failure before any judge tokens are spent.
- **Separate judge, local scoring.** The judge is a different backend instance running at temperature 0.0, and only its per-dimension scores are used. Composite scores come from configurable weights in `Rubric`, so ranking stays auditable and can be tuned without changing prompts.
- **One finding per cycle, run sequentially.** Each cycle is a single, fully recorded transaction (prompt context, finding, provenance, scores, decision). This favors traceability over throughput, and a SIGINT handler lets the current cycle finish cleanly.
- **Zero-infrastructure state.** A single SQLite file (WAL, FTS5) plus `graph.json` in the research directory makes a research run portable and easy to inspect or delete.
- **Graceful degradation for optional dependencies.** graphify falls back to the minimal builder, Leiden to greedy modularity, Argon2id to PBKDF2, and Docker to an unsandboxed subprocess, so the core loop runs with only the six required packages.

## Known limitations

- `arx-research run` needs network access to an LLM provider. It is not exercised in CI.
- **Invent-mode judging:** `prompts/judge.md` asks only for the analyze-mode scores (novelty, evidence, significance, clarity, surprise). In invent mode the rubric also weights feasibility, verification, and publishability. Those count as 0 unless the judge model returns them unprompted, which limits the invent-mode composite score.
- **Invent-mode provenance:** `check_provenance` runs before judging and its result is recorded and shown to the judge, but it does not discard the finding, and the evidence-score override has no effect because the invent rubric has no `evidence` dimension. Provenance failure therefore does not change the invent-mode score or decision.
- **Script execution:** the Docker path runs with `--network=none`, so its `pip install numpy scipy sympy matplotlib` step cannot download packages and scripts get only what `python:3.11-slim` ships with. The subprocess fallback is not sandboxed: it runs LLM-generated code on the host with only a timeout, the memory limit is not applied, and the script has normal network and filesystem access. It also inherits the caller's full environment (`os.environ.copy()`), including any exported `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, so a generated script can read and send those keys. Run invent mode with Docker available, or in a disposable environment or shell that holds only a scoped key.
- **Prior art** is checked by keyword overlap, not semantic similarity. The Prior Art Scout agent is called, but its output does not yet affect the decision.
- **Wired but unused:** the `RefinementAgent` is created but not yet invoked in the invent cycle. Several options are parsed and validated but not yet acted on: `[agents].schedule`, `[research].focus` and `run --focus`, `run --mode` (the mode comes from the TOML file), `[graph].mode`, `[output].formats`, `[publication]`, and most of `[ip_protection]`.
- **IP protection** (`arx_research/ip/`) is library code covered by unit tests. `ResearchStore` accepts `encrypt_fn`/`decrypt_fn` hooks, but the CLI does not yet pass them, does not write the hash log, and does not call the consumer-endpoint guard.
- **Paper scaffold text:** the generated `PAPER_SCAFFOLD.md` describes the pipeline as ending in "refinement" and echoes `[ip_protection].encryption_at_rest` and a hash-log path from the config, even though refinement is not run and encryption and the hash log are not applied. Edit those lines before sharing a scaffold.
- **graphify adapter:** the `graphifyy` integration in `arx_research/graph/builder.py` is a placeholder that has not been tested against a current `graphifyy` release. If `graphifyy` imports and its build returns an object without a `.graph` attribute, the builder returns an empty graph instead of falling back. Set `[graph].engine = "minimal"` (as both examples do) for predictable results.
- **OpenAI-compatible backend:** the CLI does not pass a custom `base_url` or key variable from the config, so local servers such as Ollama or vLLM cannot yet be configured from `arx-research.toml`.
- The minimal graph builder reads only `.md`, `.txt`, and `.py` files. The `video` extra (`faster-whisper`, `yt-dlp`) is declared but not used by any code yet.

## License

Released under the [MIT License](LICENSE).
