"""Shared test fixtures for arx-research tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from arx_research.db.store import ResearchStore

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SAMPLE_CONFIG = FIXTURES_DIR / "sample_config.toml"
SAMPLE_CORPUS = FIXTURES_DIR / "sample_corpus"


@pytest.fixture
def tmp_dir(tmp_path: Path) -> Path:
    """Return a temporary directory for test output."""
    return tmp_path


@pytest.fixture
def sample_config_path() -> Path:
    """Path to the sample config TOML."""
    return SAMPLE_CONFIG


@pytest.fixture
def store(tmp_path: Path) -> ResearchStore:
    """Create a fresh ResearchStore in a temp directory."""
    db_path = tmp_path / "test_findings.db"
    s = ResearchStore(db_path)
    yield s
    s.close()


@pytest.fixture
def populated_store(store: ResearchStore) -> ResearchStore:
    """A store pre-populated with a few findings for query tests."""
    # Finding 1: kept, high score
    fid1 = store.create_finding(
        cycle_id=1,
        agent_role="explorer",
        claim_text="GraphRAG community summaries outperform chunk retrieval for global queries",
        evidence_chain=["node_1", "node_2"],
        reasoning="Cross-document patterns visible in community structure",
        category="connection",
    )
    store.complete_finding(
        fid1,
        status="keep",
        novelty_score=0.90,
        evidence_score=0.85,
        significance_score=0.80,
        clarity_score=0.75,
        surprise_score=0.85,
        composite_score=0.85,
        provenance_check="pass",
    )

    # Finding 2: parked
    fid2 = store.create_finding(
        cycle_id=2,
        agent_role="critic",
        claim_text="Leiden clustering may be unstable for very small graphs",
        evidence_chain=["node_3"],
        reasoning="Edge cases in community detection",
        category="gap",
    )
    store.complete_finding(
        fid2,
        status="park",
        novelty_score=0.50,
        evidence_score=0.60,
        significance_score=0.55,
        clarity_score=0.70,
        surprise_score=0.40,
        composite_score=0.55,
        provenance_check="pass",
    )

    # Finding 3: discarded
    fid3 = store.create_finding(
        cycle_id=3,
        agent_role="explorer",
        claim_text="Transformers are neural networks",
        evidence_chain=["node_99"],
        reasoning="Trivially obvious",
        category="connection",
    )
    store.complete_finding(
        fid3,
        status="discard",
        novelty_score=0.05,
        evidence_score=0.30,
        significance_score=0.10,
        clarity_score=0.90,
        surprise_score=0.00,
        composite_score=0.18,
        provenance_check="fail",
        hallucination_flag=True,
    )
    store.discard_finding(fid3, reason="Trivially obvious, no novelty")

    return store
