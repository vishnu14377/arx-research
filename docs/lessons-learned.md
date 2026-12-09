# Lessons Learned

_Updated as corrections and patterns are identified._

## L1: _parse_json must try raw JSON.loads() FIRST
When JSON values contain backtick fences (e.g. verification scripts in reasoning field),
the fence-stripping regex incorrectly extracts inner code blocks instead of parsing
the valid outer JSON. Fix: always attempt `json.loads(cleaned)` before any fence stripping.

## L2: Invent-mode judge responses need invent-mode dimension names
Judge responses for invent mode must use `feasibility_score`, `verification_score`,
`publishability_score` — not analyze-mode keys like `evidence_score`, `clarity_score`.

## L3: Agent schedule counter is already incremented before _select_agent_role
`self._cycle_count` is incremented at the top of `run_one_cycle()`. Don't add +1 again
in `_select_agent_role()`.
