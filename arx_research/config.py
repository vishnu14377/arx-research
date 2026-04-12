"""Configuration loader and validator for arx-research.

Reads arx-research.toml from the project root, validates all fields,
and returns typed dataclasses for each config section.
"""

from __future__ import annotations

import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

VALID_AGENT_ROLES = frozenset(
    {"explorer", "critic", "synthesizer", "contrarian", "scoper"}
)
VALID_INVENTION_AGENTS = frozenset(
    {"inventor", "feasibility", "prior_art", "verifier", "refinement"}
)
VALID_MODES = frozenset({"analyze", "invent"})
VALID_SCHEDULES = frozenset({"research_default", "round_robin", "weighted"})
VALID_GRAPH_ENGINES = frozenset({"graphify", "minimal"})
VALID_PROVIDERS = frozenset({"anthropic", "openai", "openai_compat"})
VALID_ENCRYPTION_ALGOS = frozenset({"AES-256-GCM"})
VALID_KEY_DERIVATIONS = frozenset({"argon2id"})
VALID_TIMESTAMP_SERVICES = frozenset({"local", "opentimestamps"})
VALID_PUBLICATION_FORMATS = frozenset({"paper_scaffold", "report", "both"})


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    corpus_dir: str = "./corpus"
    corpus_files: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ResearchConfig:
    mode: str = "analyze"
    max_cycles: int = 20
    focus: str = ""
    min_composite_score: float = 0.70
    park_score_range: tuple[float, float] = (0.40, 0.69)
    synthesizer_interval: int = 5
    scoper_interval: int = 10
    max_finding_length_words: int = 200
    require_provenance: bool = True


@dataclass(frozen=True)
class AgentsConfig:
    roles: list[str] = field(
        default_factory=lambda: [
            "explorer", "critic", "synthesizer", "contrarian", "scoper"
        ]
    )
    schedule: str = "research_default"
    explorer_temperature: float = 0.9
    critic_temperature: float = 0.3
    synthesizer_temperature: float = 0.5
    contrarian_temperature: float = 0.7
    scoper_temperature: float = 0.4


@dataclass(frozen=True)
class JudgeConfig:
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-20250514"
    rubric_weights: dict[str, float] = field(
        default_factory=lambda: {
            "novelty": 0.30,
            "evidence": 0.25,
            "significance": 0.25,
            "clarity": 0.10,
            "surprise": 0.10,
        }
    )
    hallucination_auto_discard: bool = True
    provenance_required: bool = True


@dataclass(frozen=True)
class GraphConfig:
    engine: str = "graphify"
    mode: str = "deep"
    directed: bool = True
    recompute_communities_each_cycle: bool = True


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "anthropic"
    model: str = "claude-opus-4-5"
    api_key_env: str = "ANTHROPIC_API_KEY"


@dataclass(frozen=True)
class InventionConfig:
    inventor_temperature: float = 1.0
    feasibility_temperature: float = 0.1
    verifier_temperature: float = 0.1
    prior_art_check: bool = True
    prior_art_similarity_threshold: float = 0.8
    require_computational_verification: bool = True
    verification_timeout_seconds: int = 60
    verification_memory_mb: int = 2048
    verification_languages: list[str] = field(
        default_factory=lambda: ["python", "julia"]
    )
    allow_theoretical_unverified: bool = True
    max_invention_length_words: int = 300
    refinement_pass: bool = True


@dataclass(frozen=True)
class IPProtectionConfig:
    enabled: bool = False
    require_api_mode: bool = True
    require_zdr: bool = True
    encryption_at_rest: bool = True
    encryption_algorithm: str = "AES-256-GCM"
    key_derivation: str = "argon2id"
    timestamp_hashes: bool = True
    timestamp_service: str = "local"
    disable_git_in_invent: bool = True
    disable_clipboard_in_report: bool = True
    export_requires_passphrase: bool = True
    plaintext_export_allowed: bool = False


@dataclass(frozen=True)
class PublicationConfig:
    output_format: str = "report"
    auto_generate_abstract: bool = True
    auto_generate_figures: bool = True
    include_verification_scripts: bool = True
    include_dead_ends: bool = True
    include_ip_hashes: bool = True


@dataclass(frozen=True)
class OutputConfig:
    report_dir: str = "./research"
    formats: list[str] = field(default_factory=lambda: ["md", "json"])
    include_provenance: bool = True
    include_dead_ends: bool = True


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container."""
    project: ProjectConfig
    research: ResearchConfig
    agents: AgentsConfig
    judge: JudgeConfig
    graph: GraphConfig
    llm: LLMConfig
    invention: InventionConfig
    ip_protection: IPProtectionConfig
    publication: PublicationConfig
    output: OutputConfig


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _err(msg: str) -> None:
    """Print error to stderr and raise SystemExit."""
    print(f"arx-research config error: {msg}", file=sys.stderr)
    raise SystemExit(1)


def _validate_roles(roles: list[str]) -> None:
    for r in roles:
        if r not in VALID_AGENT_ROLES:
            _err(
                f"Invalid agent role '{r}'. "
                f"Valid roles: {sorted(VALID_AGENT_ROLES)}"
            )


def _validate_rubric_weights(weights: dict[str, float], mode: str) -> None:
    if mode == "analyze":
        expected_keys = {"novelty", "evidence", "significance", "clarity", "surprise"}
    else:
        expected_keys = {
            "novelty", "feasibility", "verification", "significance", "publishability"
        }

    given_keys = set(weights.keys())
    if given_keys != expected_keys:
        _err(
            f"Rubric weights keys must be {sorted(expected_keys)}, "
            f"got {sorted(given_keys)}"
        )

    total = sum(weights.values())
    if not (0.99 <= total <= 1.01):
        _err(f"Rubric weights must sum to 1.0, got {total:.4f}")


def _validate_mode(mode: str) -> None:
    if mode not in VALID_MODES:
        _err(f"Invalid mode '{mode}'. Valid modes: {sorted(VALID_MODES)}")


def _validate_schedule(schedule: str) -> None:
    if schedule not in VALID_SCHEDULES:
        _err(
            f"Invalid schedule '{schedule}'. "
            f"Valid schedules: {sorted(VALID_SCHEDULES)}"
        )


def _validate_provider(provider: str, context: str) -> None:
    if provider not in VALID_PROVIDERS:
        _err(
            f"Invalid provider '{provider}' in [{context}]. "
            f"Valid providers: {sorted(VALID_PROVIDERS)}"
        )


# ---------------------------------------------------------------------------
# TOML → Dataclass converters
# ---------------------------------------------------------------------------

def _parse_project(raw: dict[str, Any]) -> ProjectConfig:
    if "name" not in raw:
        _err("[project] must have a 'name' field")
    return ProjectConfig(
        name=raw["name"],
        corpus_dir=raw.get("corpus_dir", "./corpus"),
        corpus_files=raw.get("corpus_files", []),
    )


def _parse_research(raw: dict[str, Any]) -> ResearchConfig:
    mode = raw.get("mode", "analyze")
    _validate_mode(mode)

    park = raw.get("park_score_range", [0.40, 0.69])
    if isinstance(park, list):
        park = tuple(park)

    return ResearchConfig(
        mode=mode,
        max_cycles=raw.get("max_cycles", 20),
        focus=raw.get("focus", ""),
        min_composite_score=raw.get("min_composite_score", 0.70),
        park_score_range=park,
        synthesizer_interval=raw.get("synthesizer_interval", 5),
        scoper_interval=raw.get("scoper_interval", 10),
        max_finding_length_words=raw.get("max_finding_length_words", 200),
        require_provenance=raw.get("require_provenance", True),
    )


def _parse_agents(raw: dict[str, Any]) -> AgentsConfig:
    roles = raw.get(
        "roles",
        ["explorer", "critic", "synthesizer", "contrarian", "scoper"],
    )
    _validate_roles(roles)

    schedule = raw.get("schedule", "research_default")
    _validate_schedule(schedule)

    return AgentsConfig(
        roles=roles,
        schedule=schedule,
        explorer_temperature=raw.get("explorer_temperature", 0.9),
        critic_temperature=raw.get("critic_temperature", 0.3),
        synthesizer_temperature=raw.get("synthesizer_temperature", 0.5),
        contrarian_temperature=raw.get("contrarian_temperature", 0.7),
        scoper_temperature=raw.get("scoper_temperature", 0.4),
    )


def _parse_judge(raw: dict[str, Any], mode: str) -> JudgeConfig:
    provider = raw.get("provider", "anthropic")
    _validate_provider(provider, "judge")

    weights = raw.get("rubric_weights", None)
    if weights is None:
        if mode == "analyze":
            weights = {
                "novelty": 0.30, "evidence": 0.25, "significance": 0.25,
                "clarity": 0.10, "surprise": 0.10,
            }
        else:
            weights = {
                "novelty": 0.25, "feasibility": 0.20, "verification": 0.25,
                "significance": 0.20, "publishability": 0.10,
            }

    _validate_rubric_weights(weights, mode)

    return JudgeConfig(
        provider=provider,
        model=raw.get("model", "claude-sonnet-4-20250514"),
        rubric_weights=weights,
        hallucination_auto_discard=raw.get("hallucination_auto_discard", True),
        provenance_required=raw.get("provenance_required", True),
    )


def _parse_graph(raw: dict[str, Any]) -> GraphConfig:
    engine = raw.get("engine", "graphify")
    if engine not in VALID_GRAPH_ENGINES:
        _err(f"Invalid graph engine '{engine}'. Valid: {sorted(VALID_GRAPH_ENGINES)}")
    return GraphConfig(
        engine=engine,
        mode=raw.get("mode", "deep"),
        directed=raw.get("directed", True),
        recompute_communities_each_cycle=raw.get(
            "recompute_communities_each_cycle", True
        ),
    )


def _parse_llm(raw: dict[str, Any]) -> LLMConfig:
    provider = raw.get("provider", "anthropic")
    _validate_provider(provider, "llm")
    return LLMConfig(
        provider=provider,
        model=raw.get("model", "claude-opus-4-5"),
        api_key_env=raw.get("api_key_env", "ANTHROPIC_API_KEY"),
    )


def _parse_invention(raw: dict[str, Any]) -> InventionConfig:
    return InventionConfig(
        inventor_temperature=raw.get("inventor_temperature", 1.0),
        feasibility_temperature=raw.get("feasibility_temperature", 0.1),
        verifier_temperature=raw.get("verifier_temperature", 0.1),
        prior_art_check=raw.get("prior_art_check", True),
        prior_art_similarity_threshold=raw.get(
            "prior_art_similarity_threshold", 0.8
        ),
        require_computational_verification=raw.get(
            "require_computational_verification", True
        ),
        verification_timeout_seconds=raw.get("verification_timeout_seconds", 60),
        verification_memory_mb=raw.get("verification_memory_mb", 2048),
        verification_languages=raw.get(
            "verification_languages", ["python", "julia"]
        ),
        allow_theoretical_unverified=raw.get("allow_theoretical_unverified", True),
        max_invention_length_words=raw.get("max_invention_length_words", 300),
        refinement_pass=raw.get("refinement_pass", True),
    )


def _parse_ip_protection(raw: dict[str, Any]) -> IPProtectionConfig:
    algo = raw.get("encryption_algorithm", "AES-256-GCM")
    if algo not in VALID_ENCRYPTION_ALGOS:
        _err(f"Invalid encryption algorithm '{algo}'")
    kd = raw.get("key_derivation", "argon2id")
    if kd not in VALID_KEY_DERIVATIONS:
        _err(f"Invalid key derivation '{kd}'")
    ts = raw.get("timestamp_service", "local")
    if ts not in VALID_TIMESTAMP_SERVICES:
        _err(f"Invalid timestamp service '{ts}'")

    return IPProtectionConfig(
        enabled=raw.get("enabled", False),
        require_api_mode=raw.get("require_api_mode", True),
        require_zdr=raw.get("require_zdr", True),
        encryption_at_rest=raw.get("encryption_at_rest", True),
        encryption_algorithm=algo,
        key_derivation=kd,
        timestamp_hashes=raw.get("timestamp_hashes", True),
        timestamp_service=ts,
        disable_git_in_invent=raw.get("disable_git_in_invent", True),
        disable_clipboard_in_report=raw.get("disable_clipboard_in_report", True),
        export_requires_passphrase=raw.get("export_requires_passphrase", True),
        plaintext_export_allowed=raw.get("plaintext_export_allowed", False),
    )


def _parse_publication(raw: dict[str, Any]) -> PublicationConfig:
    fmt = raw.get("output_format", "report")
    if fmt not in VALID_PUBLICATION_FORMATS:
        _err(f"Invalid publication format '{fmt}'")
    return PublicationConfig(
        output_format=fmt,
        auto_generate_abstract=raw.get("auto_generate_abstract", True),
        auto_generate_figures=raw.get("auto_generate_figures", True),
        include_verification_scripts=raw.get("include_verification_scripts", True),
        include_dead_ends=raw.get("include_dead_ends", True),
        include_ip_hashes=raw.get("include_ip_hashes", True),
    )


def _parse_output(raw: dict[str, Any]) -> OutputConfig:
    return OutputConfig(
        report_dir=raw.get("report_dir", "./research"),
        formats=raw.get("formats", ["md", "json"]),
        include_provenance=raw.get("include_provenance", True),
        include_dead_ends=raw.get("include_dead_ends", True),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load and validate arx-research.toml.

    Parameters
    ----------
    config_path : path to TOML file. Defaults to ``arx-research.toml``
        in the current directory.

    Returns
    -------
    AppConfig with all sections validated.
    """
    if config_path is None:
        config_path = Path("arx-research.toml")
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        _err(f"Config file not found: {config_path}")

    with open(config_path, "rb") as f:
        try:
            raw = tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            _err(f"Invalid TOML: {exc}")

    # [project] is required
    if "project" not in raw:
        _err("[project] section is required in config")

    project = _parse_project(raw["project"])
    research = _parse_research(raw.get("research", {}))
    agents = _parse_agents(raw.get("agents", {}))
    judge = _parse_judge(raw.get("judge", {}), research.mode)
    graph = _parse_graph(raw.get("graph", {}))
    llm = _parse_llm(raw.get("llm", {}))
    invention = _parse_invention(raw.get("invention", {}))
    ip_protection = _parse_ip_protection(raw.get("ip_protection", {}))
    publication = _parse_publication(raw.get("publication", {}))
    output = _parse_output(raw.get("output", {}))

    return AppConfig(
        project=project,
        research=research,
        agents=agents,
        judge=judge,
        graph=graph,
        llm=llm,
        invention=invention,
        ip_protection=ip_protection,
        publication=publication,
        output=output,
    )
