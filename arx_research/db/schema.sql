-- ARX-RESEARCH database schema
-- SQLite with WAL mode, foreign keys ON

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- -------------------------------------------------------------------
-- Config snapshots — record config at time of each run
-- -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS config_snapshots (
    snapshot_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    config_json     TEXT    NOT NULL,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- -------------------------------------------------------------------
-- Findings — every research finding, scored and categorized
-- -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS findings (
    finding_id          TEXT    PRIMARY KEY,          -- f-0001, f-0002, ...
    cycle_id            INTEGER NOT NULL,
    agent_role          TEXT    NOT NULL,             -- explorer, critic, synthesizer, contrarian, scoper, inventor, ...
    status              TEXT    NOT NULL DEFAULT 'pending',  -- keep, park, discard, pending
    claim_text          TEXT    NOT NULL,
    evidence_chain      TEXT    NOT NULL DEFAULT '[]',       -- JSON list of graph node IDs
    reasoning           TEXT    NOT NULL DEFAULT '',
    category            TEXT    NOT NULL DEFAULT '',         -- connection, gap, contradiction, extension, method, algorithm, architecture, theory, optimization
    related_findings    TEXT    NOT NULL DEFAULT '[]',       -- JSON list of finding IDs
    novelty_score       REAL,
    evidence_score      REAL,
    significance_score  REAL,
    clarity_score       REAL,
    surprise_score      REAL,
    composite_score     REAL,
    hallucination_flag  INTEGER NOT NULL DEFAULT 0,          -- 0=false, 1=true
    provenance_check    TEXT    NOT NULL DEFAULT '',         -- pass | fail
    parent_finding_id   TEXT,
    source_community    INTEGER,
    judge_reasoning     TEXT    NOT NULL DEFAULT '',
    -- V2 invention fields
    mechanism           TEXT    NOT NULL DEFAULT '',
    testable_prediction TEXT    NOT NULL DEFAULT '',
    expected_result     TEXT    NOT NULL DEFAULT '',
    feasibility_score   REAL,
    verification_status TEXT    NOT NULL DEFAULT '',         -- pass, fail, inconclusive, not_computable, ''
    created_at          TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (parent_finding_id) REFERENCES findings(finding_id)
);

-- -------------------------------------------------------------------
-- Hypotheses — proposed research directions
-- -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS hypotheses (
    hypothesis_id   TEXT    PRIMARY KEY,
    finding_id      TEXT,
    description     TEXT    NOT NULL,
    status          TEXT    NOT NULL DEFAULT 'proposed',  -- proposed, testing, confirmed, rejected
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (finding_id) REFERENCES findings(finding_id)
);

-- -------------------------------------------------------------------
-- Dead ends — discarded findings with reasons
-- -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dead_ends (
    dead_end_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    finding_id      TEXT    NOT NULL,
    reason          TEXT    NOT NULL,
    agent_role      TEXT    NOT NULL,
    claim_summary   TEXT    NOT NULL,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (finding_id) REFERENCES findings(finding_id)
);

-- -------------------------------------------------------------------
-- Evaluations — full judge rubric scores per finding
-- -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    finding_id      TEXT    NOT NULL,
    novelty_score   REAL    NOT NULL,
    evidence_score  REAL    NOT NULL,
    significance_score REAL NOT NULL,
    clarity_score   REAL    NOT NULL,
    surprise_score  REAL    NOT NULL,
    composite_score REAL    NOT NULL,
    hallucination_flag INTEGER NOT NULL DEFAULT 0,
    provenance_check TEXT   NOT NULL,
    judge_reasoning TEXT    NOT NULL DEFAULT '',
    -- V2 invention eval fields
    feasibility_score   REAL,
    verification_score  REAL,
    publishability_score REAL,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (finding_id) REFERENCES findings(finding_id)
);

-- -------------------------------------------------------------------
-- Provenance — finding → graph node → source file mapping
-- -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS provenance (
    provenance_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    finding_id      TEXT    NOT NULL,
    node_id         TEXT    NOT NULL,
    source_file     TEXT    NOT NULL DEFAULT '',
    node_content    TEXT    NOT NULL DEFAULT '',
    valid           INTEGER NOT NULL DEFAULT 1,        -- 1=valid, 0=invalid
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (finding_id) REFERENCES findings(finding_id)
);

-- -------------------------------------------------------------------
-- Lessons — self-improvement rules
-- -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS lessons (
    lesson_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    finding_id      TEXT,
    agent_role      TEXT    NOT NULL DEFAULT '',
    lesson_text     TEXT    NOT NULL,
    trigger_pattern TEXT    NOT NULL DEFAULT '',        -- what caused this lesson
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (finding_id) REFERENCES findings(finding_id)
);

-- -------------------------------------------------------------------
-- Scope decisions — scoper agent recommendations
-- -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS scope_decisions (
    decision_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    cycle_id        INTEGER NOT NULL,
    recommendation  TEXT    NOT NULL,                   -- narrow, expand, maintain
    reasoning       TEXT    NOT NULL DEFAULT '',
    adopted         INTEGER NOT NULL DEFAULT 0,        -- 0=false, 1=true
    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- -------------------------------------------------------------------
-- Verification results (V2) — computational verification outcomes
-- -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS verification_results (
    verification_id TEXT    PRIMARY KEY,                -- v-0001, v-0002, ...
    finding_id      TEXT    NOT NULL,
    verification_type TEXT  NOT NULL DEFAULT '',        -- algorithmic, mathematical, statistical, architectural, theoretical
    script_language TEXT    NOT NULL DEFAULT 'python',
    script          TEXT    NOT NULL DEFAULT '',
    script_sha256   TEXT    NOT NULL DEFAULT '',
    execution_time_seconds REAL,
    exit_code       INTEGER,
    stdout          TEXT    NOT NULL DEFAULT '',
    stderr          TEXT    NOT NULL DEFAULT '',
    status          TEXT    NOT NULL DEFAULT '',        -- pass, fail, inconclusive, not_computable
    tests_run       INTEGER NOT NULL DEFAULT 0,
    tests_passed    INTEGER NOT NULL DEFAULT 0,
    tests_failed    INTEGER NOT NULL DEFAULT 0,
    notes           TEXT    NOT NULL DEFAULT '',
    figures_json    TEXT    NOT NULL DEFAULT '[]',      -- JSON list of figure filenames
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (finding_id) REFERENCES findings(finding_id)
);

-- -------------------------------------------------------------------
-- FTS5 virtual table on findings for full-text search
-- -------------------------------------------------------------------
CREATE VIRTUAL TABLE IF NOT EXISTS findings_fts USING fts5(
    finding_id,
    claim_text,
    category,
    content=findings,
    content_rowid=rowid
);

-- -------------------------------------------------------------------
-- Triggers to keep FTS in sync
-- -------------------------------------------------------------------
CREATE TRIGGER IF NOT EXISTS findings_ai AFTER INSERT ON findings BEGIN
    INSERT INTO findings_fts(rowid, finding_id, claim_text, category)
    VALUES (new.rowid, new.finding_id, new.claim_text, new.category);
END;

CREATE TRIGGER IF NOT EXISTS findings_au AFTER UPDATE ON findings BEGIN
    INSERT INTO findings_fts(findings_fts, rowid, finding_id, claim_text, category)
    VALUES ('delete', old.rowid, old.finding_id, old.claim_text, old.category);
    INSERT INTO findings_fts(rowid, finding_id, claim_text, category)
    VALUES (new.rowid, new.finding_id, new.claim_text, new.category);
END;

CREATE TRIGGER IF NOT EXISTS findings_ad AFTER DELETE ON findings BEGIN
    INSERT INTO findings_fts(findings_fts, rowid, finding_id, claim_text, category)
    VALUES ('delete', old.rowid, old.finding_id, old.claim_text, old.category);
END;

-- -------------------------------------------------------------------
-- Indexes
-- -------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_findings_status ON findings(status);
CREATE INDEX IF NOT EXISTS idx_findings_agent_role ON findings(agent_role);
CREATE INDEX IF NOT EXISTS idx_findings_category ON findings(category);
CREATE INDEX IF NOT EXISTS idx_findings_composite_score ON findings(composite_score);
CREATE INDEX IF NOT EXISTS idx_findings_cycle_id ON findings(cycle_id);
CREATE INDEX IF NOT EXISTS idx_dead_ends_finding_id ON dead_ends(finding_id);
CREATE INDEX IF NOT EXISTS idx_evaluations_finding_id ON evaluations(finding_id);
CREATE INDEX IF NOT EXISTS idx_provenance_finding_id ON provenance(finding_id);
CREATE INDEX IF NOT EXISTS idx_lessons_agent_role ON lessons(agent_role);
CREATE INDEX IF NOT EXISTS idx_verification_finding_id ON verification_results(finding_id);
