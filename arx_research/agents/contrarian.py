"""Contrarian agent — argues the opposite of the strongest claim."""

from arx_research.agents.base import BaseResearchAgent


class ContrarianAgent(BaseResearchAgent):
    """Invert the strongest claim and argue the opposite.

    If the opposite holds, the original claim is weak.
    Default temperature: 0.7
    """

    role = "contrarian"
