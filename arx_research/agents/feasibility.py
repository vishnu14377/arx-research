"""Feasibility checker agent — evaluates whether an invention is possible."""

from arx_research.agents.base import BaseResearchAgent


class FeasibilityAgent(BaseResearchAgent):
    """Evaluate whether an invention is physically/mathematically/computationally possible.

    Operates at temperature 0.1 for maximum precision.
    """

    role = "feasibility"
