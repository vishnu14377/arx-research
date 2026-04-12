"""Tests for arx_research.config — TOML loading and validation."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from arx_research.config import load_config, AppConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_toml(tmp_path: Path, content: str) -> Path:
    """Write a TOML string to a temp file and return its path."""
    p = tmp_path / "arx-research.toml"
    p.write_text(textwrap.dedent(content))
    return p


# ---------------------------------------------------------------------------
# Valid config loads
# ---------------------------------------------------------------------------

class TestValidConfig:
    def test_sample_config_loads(self, sample_config_path: Path) -> None:
        config = load_config(sample_config_path)
        assert isinstance(config, AppConfig)
        assert config.project.name == "test-project"
        assert config.research.mode == "analyze"
        assert config.research.max_cycles == 10

    def test_all_sections_present(self, sample_config_path: Path) -> None:
        config = load_config(sample_config_path)
        assert config.project is not None
        assert config.research is not None
        assert config.agents is not None
        assert config.judge is not None
        assert config.graph is not None
        assert config.llm is not None
        assert config.invention is not None
        assert config.ip_protection is not None
        assert config.publication is not None
        assert config.output is not None

    def test_agent_roles(self, sample_config_path: Path) -> None:
        config = load_config(sample_config_path)
        assert "explorer" in config.agents.roles
        assert "critic" in config.agents.roles
        assert "synthesizer" in config.agents.roles
        assert "contrarian" in config.agents.roles
        assert "scoper" in config.agents.roles

    def test_rubric_weights_sum_to_one(self, sample_config_path: Path) -> None:
        config = load_config(sample_config_path)
        total = sum(config.judge.rubric_weights.values())
        assert abs(total - 1.0) < 0.01

    def test_temperatures(self, sample_config_path: Path) -> None:
        config = load_config(sample_config_path)
        assert config.agents.explorer_temperature == 0.9
        assert config.agents.critic_temperature == 0.3

    def test_minimal_config(self, tmp_path: Path) -> None:
        """Only [project] is required; everything else has defaults."""
        p = _write_toml(tmp_path, '''
            [project]
            name = "minimal"
        ''')
        config = load_config(p)
        assert config.project.name == "minimal"
        assert config.research.mode == "analyze"
        assert config.research.max_cycles == 20

    def test_invent_mode_default_weights(self, tmp_path: Path) -> None:
        """Invent mode should get invention rubric weights by default."""
        p = _write_toml(tmp_path, '''
            [project]
            name = "invent-test"
            [research]
            mode = "invent"
        ''')
        config = load_config(p)
        assert "feasibility" in config.judge.rubric_weights
        assert "verification" in config.judge.rubric_weights

    def test_park_score_range_tuple(self, sample_config_path: Path) -> None:
        config = load_config(sample_config_path)
        assert config.research.park_score_range == (0.40, 0.69)

    def test_frozen_dataclasses(self, sample_config_path: Path) -> None:
        config = load_config(sample_config_path)
        with pytest.raises(AttributeError):
            config.project.name = "changed"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Invalid configs — should raise SystemExit(1)
# ---------------------------------------------------------------------------

class TestInvalidConfig:
    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit):
            load_config(tmp_path / "nonexistent.toml")

    def test_missing_project_section(self, tmp_path: Path) -> None:
        p = _write_toml(tmp_path, '''
            [research]
            max_cycles = 10
        ''')
        with pytest.raises(SystemExit):
            load_config(p)

    def test_missing_project_name(self, tmp_path: Path) -> None:
        p = _write_toml(tmp_path, '''
            [project]
            corpus_dir = "./corpus"
        ''')
        with pytest.raises(SystemExit):
            load_config(p)

    def test_invalid_role(self, tmp_path: Path) -> None:
        p = _write_toml(tmp_path, '''
            [project]
            name = "bad-roles"
            [agents]
            roles = ["explorer", "hacker"]
        ''')
        with pytest.raises(SystemExit):
            load_config(p)

    def test_invalid_mode(self, tmp_path: Path) -> None:
        p = _write_toml(tmp_path, '''
            [project]
            name = "bad-mode"
            [research]
            mode = "summarize"
        ''')
        with pytest.raises(SystemExit):
            load_config(p)

    def test_invalid_schedule(self, tmp_path: Path) -> None:
        p = _write_toml(tmp_path, '''
            [project]
            name = "bad-schedule"
            [agents]
            schedule = "chaos"
        ''')
        with pytest.raises(SystemExit):
            load_config(p)

    def test_rubric_weights_wrong_sum(self, tmp_path: Path) -> None:
        p = _write_toml(tmp_path, '''
            [project]
            name = "bad-weights"
            [judge]
            rubric_weights = { novelty = 0.50, evidence = 0.50, significance = 0.50, clarity = 0.10, surprise = 0.10 }
        ''')
        with pytest.raises(SystemExit):
            load_config(p)

    def test_rubric_weights_wrong_keys(self, tmp_path: Path) -> None:
        p = _write_toml(tmp_path, '''
            [project]
            name = "bad-keys"
            [judge]
            rubric_weights = { novelty = 0.50, magic = 0.50 }
        ''')
        with pytest.raises(SystemExit):
            load_config(p)

    def test_invalid_provider(self, tmp_path: Path) -> None:
        p = _write_toml(tmp_path, '''
            [project]
            name = "bad-provider"
            [llm]
            provider = "google"
        ''')
        with pytest.raises(SystemExit):
            load_config(p)

    def test_invalid_toml_syntax(self, tmp_path: Path) -> None:
        p = tmp_path / "arx-research.toml"
        p.write_text("this is not valid toml {{{}}")
        with pytest.raises(SystemExit):
            load_config(p)

    def test_invalid_encryption_algo(self, tmp_path: Path) -> None:
        p = _write_toml(tmp_path, '''
            [project]
            name = "bad-encryption"
            [ip_protection]
            encryption_algorithm = "ROT13"
        ''')
        with pytest.raises(SystemExit):
            load_config(p)

    def test_invent_mode_with_analyze_weights(self, tmp_path: Path) -> None:
        """Invent mode with analyze rubric keys should fail."""
        p = _write_toml(tmp_path, '''
            [project]
            name = "mismatch"
            [research]
            mode = "invent"
            [judge]
            rubric_weights = { novelty = 0.30, evidence = 0.25, significance = 0.25, clarity = 0.10, surprise = 0.10 }
        ''')
        with pytest.raises(SystemExit):
            load_config(p)
