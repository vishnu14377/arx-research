"""Rubric definition and composite score calculation for arx-research.

Two weight sets:
- ANALYZE mode: novelty, evidence, significance, clarity, surprise
- INVENT mode: novelty, feasibility, verification, significance, publishability
"""

from __future__ import annotations

from dataclasses import dataclass, field


# Default weight sets per PRD
ANALYZE_WEIGHTS: dict[str, float] = {
    "novelty": 0.30,
    "evidence": 0.25,
    "significance": 0.25,
    "clarity": 0.10,
    "surprise": 0.10,
}

INVENT_WEIGHTS: dict[str, float] = {
    "novelty": 0.25,
    "feasibility": 0.20,
    "verification": 0.25,
    "significance": 0.20,
    "publishability": 0.10,
}


@dataclass
class Rubric:
    """Evaluation rubric with configurable weights.

    Parameters
    ----------
    weights : Dimension name → weight mapping. Must sum to ~1.0.
    mode : ``"analyze"`` or ``"invent"``. Used for default weights.
    """
    weights: dict[str, float] = field(default_factory=dict)
    mode: str = "analyze"

    def __post_init__(self) -> None:
        if not self.weights:
            self.weights = (
                ANALYZE_WEIGHTS.copy()
                if self.mode == "analyze"
                else INVENT_WEIGHTS.copy()
            )

    @property
    def dimensions(self) -> list[str]:
        """Return the rubric dimension names."""
        return list(self.weights.keys())

    def compute_composite(self, scores: dict[str, float]) -> float:
        """Compute weighted composite score from dimension scores.

        Parameters
        ----------
        scores : Dimension name → score (0.0–1.0) mapping.
            Missing dimensions are treated as 0.0.

        Returns
        -------
        Weighted sum, clamped to [0.0, 1.0].
        """
        total = 0.0
        for dim, weight in self.weights.items():
            total += weight * scores.get(dim, 0.0)
        return max(0.0, min(1.0, total))

    def normalize_weights(self) -> None:
        """Normalize weights so they sum to exactly 1.0."""
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in self.weights.items()}


def default_rubric(mode: str = "analyze") -> Rubric:
    """Create a rubric with default weights for the given mode."""
    return Rubric(mode=mode)
