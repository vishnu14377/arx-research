"""Critic agent — pressure-tests findings for weaknesses."""

from arx_research.agents.base import BaseResearchAgent


class CriticAgent(BaseResearchAgent):
    """Pressure-test the current best findings.

    Finds counterexamples, unstated assumptions, logical gaps.
    Default temperature: 0.3
    """

    role = "critic"
